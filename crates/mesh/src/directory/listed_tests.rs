// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Devices listed in their persona's documents (persona document D4, D53).

use p2panda_core::Operation;
use p2panda_core::cbor::{decode_cbor, encode_cbor};
use stickleback::ProcessError;

use super::*;
use crate::author::MeshAuthor;
use crate::persona_fixtures::{CREATED, ListedDevice, Seeds, key, persona, public};
use crate::store::{MeshStore, MeshStoreError};
use crate::wire::{JobKind, MeshEvent, MeshExt, to_operation};

const MESH: [u8; 32] = [0x5e; 32];
const MASTER: u8 = 60;

fn seeds(tag: &'static str, base: u8) -> Seeds {
    Seeds {
        tag,
        document: base,
        author: base + 1,
        carrier: base + 2,
    }
}

fn ring() -> Vec<ListedDevice> {
    persona(
        MASTER,
        CREATED,
        &[seeds("aaaaaaaaaaaaaaaa", 61), seeds("bbbbbbbbbbbbbbbb", 64)],
    )
}

/// An author's log on the mesh.
struct Log {
    author: MeshAuthor,
    ops: Vec<Operation<MeshExt>>,
}

impl Log {
    fn new(author: MeshAuthor) -> Self {
        Self {
            author,
            ops: Vec::new(),
        }
    }

    fn op(&mut self, event: &MeshEvent) -> Operation<MeshExt> {
        let back = self.ops.last().map(|op| *op.hash.as_bytes());
        let seq = u32::try_from(self.ops.len()).unwrap();
        let op = to_operation(&self.author, MESH, event, seq, back).unwrap();
        self.ops.push(op.clone());
        op
    }
}

fn job(nonce: u64) -> MeshEvent {
    MeshEvent::JobPosted {
        kind: JobKind::Echo,
        payload: nonce.to_le_bytes().to_vec(),
        nonce,
        at_ms: nonce,
    }
}

async fn refusal(store: &MeshStore<muniment::MemoryBackend>, op: &Operation<MeshExt>) -> String {
    match store.accept(MESH, op).await {
        Err(MeshStoreError::Process(ProcessError::Rejected(reject))) => reject.code.to_string(),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// Two devices of one persona, each with its own author key, author on one
/// mesh at once. Each keeps its own log from position 0, so neither races
/// the other; a second store accepts both logs, and both authors resolve to
/// the persona.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_devices_of_one_persona_author_at_once() {
    let devices = ring();
    let here = MeshStore::in_memory();
    let mut tasks = Vec::new();
    for (index, device) in devices.iter().enumerate() {
        let store = here.clone();
        let presented = device.presented();
        let author = device.author.clone();
        tasks.push(tokio::spawn(async move {
            let mut log = Log::new(author);
            assert!(store.accept(MESH, &log.op(&presented)).await.unwrap());
            for nonce in 0..4 {
                let event = job(index as u64 * 100 + nonce);
                assert!(store.accept(MESH, &log.op(&event)).await.unwrap());
            }
            log.ops
        }));
    }
    let mut logs = Vec::new();
    for task in tasks {
        logs.push(task.await.unwrap());
    }
    assert_ne!(devices[0].author_key(), devices[1].author_key());
    for (log, device) in logs.iter().zip(&devices) {
        let seqs: Vec<_> = log.iter().map(|op| op.header.seq_num).collect();
        assert_eq!(seqs, [0, 1, 2, 3, 4]);
        assert!(
            log.iter()
                .all(|op| op.header.extensions.persona == Some(public(MASTER)))
        );
        assert!(
            log.iter()
                .all(|op| *op.header.verifying_key.as_bytes() == device.author_key())
        );
    }

    let there = MeshStore::in_memory();
    for op in here.ops(MESH).await.unwrap() {
        assert!(
            there.accept(MESH, &op).await.unwrap(),
            "the second store accepts it"
        );
    }
    let board = there.board(MESH).await.unwrap();
    assert_eq!(board.len(), 8);
    let directory = board.devices();
    for device in &devices {
        assert_eq!(
            directory.master_of(&device.author_key()),
            Some(public(MASTER))
        );
        assert_eq!(
            directory.carrier_of(&device.author_key()),
            Some(device.carrier)
        );
        assert!(directory.is_known(&device.author_key()));
    }
    assert_eq!(directory.len(), 2);
}

#[tokio::test]
async fn presented_documents_are_refused_unless_they_list_the_author_of_the_named_persona() {
    let devices = ring();
    let store = MeshStore::in_memory();

    // The header names no persona.
    let unnamed = MeshAuthor::in_process(&key(62));
    let op = Log::new(unnamed).op(&devices[0].presented());
    assert_eq!(refusal(&store, &op).await, "device-documents-unnamed");

    // A sibling's documents: verified, but they do not list this author.
    let op = Log::new(devices[1].author.clone()).op(&devices[0].presented());
    assert_eq!(
        refusal(&store, &op).await,
        "device-documents-unlisted-author"
    );

    // The header names another persona than the documents'.
    let held = key(62);
    let elsewhere = MeshAuthor::elsewhere(public(62), public(90), move |bytes| {
        Ok(held.sign(bytes).to_bytes())
    });
    let op = Log::new(elsewhere).op(&devices[0].presented());
    assert_eq!(refusal(&store, &op).await, "device-documents-other-persona");

    // A changed document no longer verifies.
    let tampered = MeshEvent::DevicePresented {
        persona_document: devices[0].persona_document.clone(),
        device_document: devices[0].device_document.replace("mesh", "mash"),
    };
    let op = Log::new(devices[0].author.clone()).op(&tampered);
    assert_eq!(refusal(&store, &op).await, "invalid-device-documents");

    // A device document from another persona does not stand under this one.
    let stranger = persona(70, CREATED, &[seeds("cccccccccccccccc", 71)]);
    let mixed = MeshEvent::DevicePresented {
        persona_document: devices[0].persona_document.clone(),
        device_document: stranger[0].device_document.clone(),
    };
    let op = Log::new(devices[0].author.clone()).op(&mixed);
    assert_eq!(refusal(&store, &op).await, "invalid-device-documents");

    assert!(
        store.ops(MESH).await.unwrap().is_empty(),
        "nothing was stored"
    );
    assert!(store.board(MESH).await.unwrap().devices().is_empty());

    let op = Log::new(devices[0].author.clone()).op(&devices[0].presented());
    assert!(store.accept(MESH, &op).await.unwrap());
    let board = store.board(MESH).await.unwrap();
    assert!(board.devices().is_listed(&devices[0].author_key()));
    assert!(
        !board.devices().is_listed(&devices[1].author_key()),
        "not yet presented"
    );
}

#[test]
fn a_directory_keeps_its_listed_half_through_serde_and_equality() {
    let devices = ring();
    let mut logs: Vec<_> = devices.iter().map(|d| Log::new(d.author.clone())).collect();
    let ops: Vec<_> = logs
        .iter_mut()
        .zip(&devices)
        .map(|(log, device)| log.op(&device.presented()))
        .collect();
    let forward = crate::JobBoard::fold(MESH, ops.iter());
    let backward = crate::JobBoard::fold(MESH, ops.iter().rev());
    assert_eq!(
        forward, backward,
        "the fold does not depend on arrival order"
    );

    let directory = forward.devices();
    let bytes = encode_cbor(directory).unwrap();
    let read: DeviceDirectory = decode_cbor(bytes.as_slice()).unwrap();
    assert_eq!(&read, directory);
    assert_eq!(
        read.master_of(&devices[1].author_key()),
        Some(public(MASTER))
    );
    assert_ne!(read, DeviceDirectory::default());

    // An attested-only directory keeps its old serialized form.
    #[derive(Serialize)]
    struct Legacy {
        devices: BTreeMap<[u8; 32], [u8; 32]>,
    }
    let mut attested = DeviceDirectory::default();
    attested.devices.insert([1; 32], [2; 32]);
    let legacy = Legacy {
        devices: attested.devices.clone(),
    };
    assert_eq!(
        encode_cbor(&attested).unwrap(),
        encode_cbor(&legacy).unwrap()
    );
}

/// A later persona document without the second device (D50): from then that
/// device resolves to nobody, whichever order the operations arrive in. What
/// it authored stays on the board.
#[test]
fn a_device_a_later_persona_document_drops_stops_resolving() {
    const LATER: &str = "2026-12-09T00:00:00Z";
    let devices = ring();
    let mut logs: Vec<_> = devices.iter().map(|d| Log::new(d.author.clone())).collect();
    let mut ops: Vec<_> = logs
        .iter_mut()
        .zip(&devices)
        .map(|(log, device)| log.op(&device.presented()))
        .collect();
    ops.push(logs[1].op(&job(7)));
    let dropped = devices[1].author_key();
    // The control: before the later document, the second device resolves.
    let before = crate::JobBoard::fold(MESH, ops.iter());
    assert_eq!(before.devices().master_of(&dropped), Some(public(MASTER)));

    let kept = persona(MASTER, LATER, &[seeds("aaaaaaaaaaaaaaaa", 61)]);
    ops.push(logs[0].op(&kept[0].presented()));
    let forward = crate::JobBoard::fold(MESH, ops.iter());
    let backward = crate::JobBoard::fold(MESH, ops.iter().rev());
    assert_eq!(forward, backward);

    let directory = forward.devices();
    let stays = devices[0].author_key();
    assert_eq!(directory.master_of(&stays), Some(public(MASTER)));
    assert_eq!(directory.carrier_of(&stays), Some(devices[0].carrier));
    assert!(!directory.is_known(&dropped));
    assert_eq!(directory.master_of(&dropped), None);
    assert_eq!(directory.carrier_of(&dropped), None);
    assert_eq!(directory.author_of_carrier(&devices[1].carrier), None);
    assert_eq!(directory.len(), 1);
    assert_eq!(forward.len(), 1, "the job it posted stays on the board");
}

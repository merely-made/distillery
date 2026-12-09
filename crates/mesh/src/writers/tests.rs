// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

use std::sync::Arc;

use identity::{IdentityProvider, InMemoryProvider};
use murm_sync::IrohOverlay;
use transport::IrohTransport;

use super::*;
use crate::MeshAuthor;
use crate::directory::MESH_AUTHOR_SALT;
use crate::persona_fixtures::{CREATED, ListedDevice, Seeds, key, persona, public};
use crate::sync::SyncedMesh;
use crate::wire::{JobKind, to_operation};

const MESH: [u8; 32] = [0x7c; 32];
const P: u8 = 60;
const ALICE: &str = "aaaaaaaaaaaaaaaa";
const BOB: &str = "bbbbbbbbbbbbbbbb";
const LATER: &str = "2026-12-09T00:00:00Z";

fn seeds(tag: &'static str, base: u8) -> Seeds {
    Seeds {
        tag,
        document: base,
        author: base + 1,
        carrier: base + 2,
    }
}

/// Join `store` ungated on a loopback overlay of its own.
async fn joined(
    store: MeshStore<muniment::MemoryBackend>,
) -> (IrohOverlay, SyncedMesh<muniment::MemoryBackend>) {
    let carrier = IrohTransport::builder(&key(99)).bind().await.expect("bind");
    let overlay = IrohOverlay::builder()
        .gossip()
        .mount(Arc::new(carrier))
        .await
        .expect("mount");
    let (host, peers) = overlay.space_parts().unwrap();
    let synced = SyncedMesh::join(&host, &peers, store, MESH).await.unwrap();
    (overlay, synced)
}

fn posted(nonce: u64) -> MeshEvent {
    MeshEvent::JobPosted {
        kind: JobKind::Echo,
        payload: b"writers".to_vec(),
        nonce,
        at_ms: nonce,
    }
}

/// Accept `device`'s presentation at log position `seq`.
async fn present(
    store: &MeshStore<muniment::MemoryBackend>,
    device: &ListedDevice,
    seq: u32,
    back: Option<[u8; 32]>,
) -> [u8; 32] {
    let op = to_operation(&device.author, MESH, &device.presented(), seq, back).unwrap();
    assert!(store.accept(MESH, &op).await.unwrap());
    *op.hash.as_bytes()
}

/// D68: the handle answers as the board's directory does, for a listed
/// author and an attested one; an author no document lists, named persona
/// or not, answers nobody.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_listed_and_an_attested_author_answer_and_a_stranger_does_not() {
    let store = MeshStore::in_memory();
    let alice = &persona(P, CREATED, &[seeds(ALICE, 61)])[0];
    present(&store, alice, 0, None).await;
    let provider = InMemoryProvider::from_seed([65; 32]);
    let attested_key = provider.derive_keypair(MESH_AUTHOR_SALT).unwrap();
    let attestation = provider.attest_derived_key(MESH_AUTHOR_SALT).unwrap();
    let attested = MeshAuthor::in_process(&attested_key);
    let event = MeshEvent::DeviceAttested {
        attestation: Box::new(attestation),
    };
    let op = to_operation(&attested, MESH, &event, 0, None).unwrap();
    assert!(store.accept(MESH, &op).await.unwrap());
    let held = key(67);
    let claims_p = MeshAuthor::elsewhere(public(67), public(P), move |bytes| {
        Ok(held.sign(bytes).to_bytes())
    });
    let op = to_operation(&claims_p, MESH, &posted(1), 0, None).unwrap();
    assert!(store.accept(MESH, &op).await.unwrap());

    let (overlay, synced) = joined(store).await;
    let writers = synced.writers();
    assert_eq!(
        writers.persona_of(&alice.author_key()),
        Some(public(P)),
        "listed"
    );
    assert_eq!(
        writers.persona_of(&attested.public_key()),
        Some(provider.master_public_key().to_bytes()),
        "attested"
    );
    assert_eq!(
        writers.persona_of(&public(67)),
        None,
        "named P, listed nowhere"
    );
    assert_eq!(writers.persona_of(&public(68)), None, "never seen");
    assert_eq!(*writers.current(), *synced.board().await.unwrap().devices());
    synced.leave().await.unwrap();
    overlay.close().await.unwrap();
}

/// D68, D70: what the store accepts after the join moves the handle before
/// the accept returns: a presentation adds a device, and a newer persona
/// document that drops it stops the handle answering for it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_device_a_newer_document_drops_stops_answering() {
    let (overlay, synced) = joined(MeshStore::in_memory()).await;
    let writers = synced.writers();
    let mut changes = writers.changes();
    let both = persona(P, CREATED, &[seeds(ALICE, 61), seeds(BOB, 71)]);
    let (alice, bob) = (&both[0], &both[1]);
    assert_eq!(writers.persona_of(&bob.author_key()), None);

    let first = present(synced.store(), alice, 0, None).await;
    present(synced.store(), bob, 0, None).await;
    assert!(changes.has_changed().unwrap(), "a change is signalled");
    changes.borrow_and_update();
    assert_eq!(writers.persona_of(&alice.author_key()), Some(public(P)));
    assert_eq!(writers.persona_of(&bob.author_key()), Some(public(P)));

    // An operation that changes no one refolds nothing.
    let bob_key = p2panda_core::VerifyingKey::from_bytes(&bob.author_key()).unwrap();
    let prev = synced.store().latest(&bob_key, MESH).await.unwrap();
    let back = prev.map(|op| *op.hash.as_bytes());
    let op = to_operation(&bob.author, MESH, &posted(2), 1, back).unwrap();
    assert!(synced.store().accept(MESH, &op).await.unwrap());
    assert!(!changes.has_changed().unwrap(), "nothing moved");

    let alone = &persona(P, LATER, &[seeds(ALICE, 61)])[0];
    present(synced.store(), alone, 1, Some(first)).await;
    assert_eq!(writers.persona_of(&bob.author_key()), None, "dropped");
    assert_eq!(writers.persona_of(&alice.author_key()), Some(public(P)));
    assert!(changes.has_changed().unwrap());
    assert_eq!(*writers.current(), *synced.board().await.unwrap().devices());
    synced.leave().await.unwrap();
    overlay.close().await.unwrap();
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! One persona's devices share a run journal (persona document D57, D64,
//! D67 to D70): each signs with its own mesh author, the mesh board says
//! who writes for the persona, and the journal's space is joined behind
//! the mesh's own gate. In process, over loopback iroh.

use super::tests::paused;
use super::*;
use mesh::gate::attestation_proof;
use mesh::persona_fixtures::{CREATED, ListedDevice, Seeds, key, persona, public};
use mesh::{Accepted, JobBoard, MESH_AUTHOR_SALT, MeshEvent, MeshStore, SyncedMesh, mesh_gate};
use muniment::MemoryBackend;
use murm_sync::{IrohOverlay, Offered, Presented};
use personae::{IdentityProvider, InMemoryProvider};
use std::time::Duration;
use transport::{IrohTransport, PeerID};

const MESH: [u8; 32] = [0x4d; 32];
const SPACE: [u8; 32] = [0x4e; 32];
const DATA: [u8; 32] = [9; 32];
/// Persona P lists Alice and Bob; persona Q lists Quinn.
const P: u8 = 120;
const Q: u8 = 130;
const ALICE: &str = "aaaaaaaaaaaaaaaa";
const BOB: &str = "bbbbbbbbbbbbbbbb";
const QUINN: &str = "cccccccccccccccc";
const LATER: &str = "2026-12-09T00:00:00Z";
const SOON: Duration = Duration::from_secs(30);
const QUIET: Duration = Duration::from_secs(4);

fn seeds(tag: &'static str, base: u8) -> Seeds {
    Seeds {
        tag,
        document: base,
        author: base + 1,
        carrier: base + 2,
    }
}

/// Writers that list the author of seed `author` under a persona other
/// than any journal here names.
pub(super) fn writers_listing_under_another_persona(author: u8) -> Writers {
    let other = &persona(
        Q,
        CREATED,
        &[Seeds {
            tag: QUINN,
            document: 131,
            author,
            carrier: 133,
        }],
    )[0];
    let op = mesh::to_operation(&other.author, MESH, &other.presented(), 0, None).unwrap();
    Writers::from_board(&JobBoard::fold(MESH, [&op]))
}

/// One device: its overlay, its gated mesh, and its journal behind the
/// mesh's gate, following the mesh's judging.
struct Device {
    overlay: IrohOverlay,
    mesh: SyncedMesh<MemoryBackend>,
    journal: Arc<PersonaRunJournal<MemoryBackend>>,
    carrier: [u8; 32],
    author: MeshAuthor,
}

async fn device(
    author: MeshAuthor,
    persona_key: [u8; 32],
    carrier: &personae::Ed25519Keypair,
    offer: Offered,
    accepted: &Accepted,
    name: &str,
) -> Device {
    let transport = IrohTransport::builder(carrier).bind().await.expect("bind");
    let overlay = IrohOverlay::builder()
        .gossip()
        .mount(Arc::new(transport))
        .await
        .expect("mount");
    let gate = Arc::new(mesh_gate(accepted, move || offer.clone()));
    let (host, peers) = overlay.space_parts().unwrap();
    let mesh = SyncedMesh::join_gated(&host, &peers, MeshStore::in_memory(), MESH, gate.clone())
        .await
        .unwrap();
    let journal = Arc::new(PersonaRunJournal::new(
        MemoryBackend::new(),
        SPACE,
        author.clone(),
        persona_key,
        mesh.writers(),
        name.into(),
        DATA,
    ));
    journal.join(&host, &peers, gate).await.unwrap();
    mesh.follow(journal.follower());
    Device {
        overlay,
        mesh,
        journal,
        carrier: carrier.public_key().to_bytes(),
        author,
    }
}

/// A listed device of `listed`, accepting `accepted`.
async fn listed(device_of: &ListedDevice, carrier: u8, accepted: &Accepted, name: &str) -> Device {
    let offer = Offered::Documents(Presented {
        persona: device_of.persona_document.clone(),
        device: device_of.device_document.clone(),
    });
    let master = device_of.author.persona().unwrap();
    device(
        device_of.author.clone(),
        master,
        &key(carrier),
        offer,
        accepted,
        name,
    )
    .await
}

async fn introduce(a: &Device, b: &Device) {
    let topics = [
        murm_sync::sync_overlay_topic(MESH),
        murm_sync::sync_overlay_topic(SPACE),
    ];
    for (from, to) in [(a, b), (b, a)] {
        from.overlay
            .add_peer(to.overlay.endpoint_addr().await.unwrap())
            .await
            .unwrap();
        let peer = PeerID::from_bytes(&to.carrier).unwrap();
        from.overlay.set_topics(peer, &topics).await.unwrap();
    }
}

/// Append a run named `run` to `device`'s journal.
fn append(device: &Device, run: &str) {
    let mut record = paused();
    record.view.run = run.into();
    device.journal.append(&record).unwrap();
}

/// Whether `device`'s journal reads `run` within `wait`.
async fn reads(device: &Device, run: &str, wait: Duration) -> bool {
    tokio::time::timeout(wait, async {
        while !device
            .journal
            .load()
            .is_ok_and(|records| records.iter().any(|record| record.view.run == run))
        {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .is_ok()
}

async fn leave(devices: Vec<Device>) {
    for device in devices {
        device.journal.shutdown().await.unwrap();
        device.mesh.leave().await.unwrap();
        device.overlay.close().await.unwrap();
    }
}

fn journal_closed(device: &Device) -> u64 {
    let joined = device.journal.joined.lock().unwrap();
    joined
        .as_ref()
        .map_or(0, |joined| joined.sync_status().closed_by_rejudge)
}

/// a: two devices of one persona, each with its own author key, write one
/// journal space and each reads the other's run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_devices_of_one_persona_read_each_others_runs() {
    let ring = persona(P, CREATED, &[seeds(ALICE, 121), seeds(BOB, 124)]);
    let accepted = Accepted::new([public(P)]);
    let alice = listed(&ring[0], 123, &accepted, "device-a").await;
    let bob = listed(&ring[1], 126, &accepted, "device-b").await;
    assert_ne!(alice.author.public_key(), bob.author.public_key());
    introduce(&alice, &bob).await;
    for (device, documents) in [(&alice, &ring[0]), (&bob, &ring[1])] {
        device
            .mesh
            .author(&device.author, &documents.presented())
            .await
            .unwrap();
    }
    append(&alice, "from-a");
    append(&bob, "from-b");
    assert!(reads(&bob, "from-a", SOON).await, "bob reads alice's run");
    assert!(reads(&alice, "from-b", SOON).await, "alice reads bob's run");
    let ops = pollster::block_on(alice.journal.operations()).unwrap();
    assert!(
        ops.iter()
            .all(|op| op.header.extensions.persona == Some(public(P)))
    );
    leave(vec![alice, bob]).await;
}

/// b: an attested writer (D58) and a listed writer of one persona read
/// each other.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_attested_writer_and_a_listed_writer_read_each_other() {
    let ring = persona(P, CREATED, &[seeds(ALICE, 121)]);
    let accepted = Accepted::new([public(P)]);
    let alice = listed(&ring[0], 123, &accepted, "device-a").await;
    let provider = InMemoryProvider::from_seed([P; 32]);
    assert_eq!(
        provider.master_public_key().to_bytes(),
        public(P),
        "one persona"
    );
    let derived = provider.derive_keypair(MESH_AUTHOR_SALT).unwrap();
    let attestation = provider.attest_derived_key(MESH_AUTHOR_SALT).unwrap();
    let offer = attestation_proof(&attestation);
    let author = MeshAuthor::in_process(&derived);
    let seeded = device(author, public(P), &derived, offer, &accepted, "device-s").await;
    introduce(&alice, &seeded).await;
    alice
        .mesh
        .author(&alice.author, &ring[0].presented())
        .await
        .unwrap();
    let attested = MeshEvent::DeviceAttested {
        attestation: Box::new(attestation),
    };
    seeded.mesh.author(&seeded.author, &attested).await.unwrap();
    append(&alice, "from-a");
    append(&seeded, "from-s");
    assert!(
        reads(&seeded, "from-a", SOON).await,
        "the attested writer reads alice"
    );
    assert!(
        reads(&alice, "from-s", SOON).await,
        "alice reads the attested writer"
    );
    leave(vec![alice, seeded]).await;
}

/// c: a writer of another persona, admitted to nothing, gets no session;
/// with the gate out of the picture its operation is refused as
/// `wrong-persona`, before the board lists it and after.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_writer_of_another_persona_gets_no_session_and_is_refused() {
    let ring = persona(P, CREATED, &[seeds(ALICE, 121)]);
    let other = persona(Q, CREATED, &[seeds(QUINN, 131)]);
    let alice = listed(&ring[0], 123, &Accepted::new([public(P)]), "device-a").await;
    let quinn = listed(&other[0], 133, &Accepted::new([public(Q)]), "device-q").await;
    introduce(&alice, &quinn).await;
    let presented = quinn
        .mesh
        .author(&quinn.author, &other[0].presented())
        .await
        .unwrap();
    append(&quinn, "from-q");
    assert!(
        !reads(&alice, "from-q", QUIET).await,
        "nothing reaches alice"
    );
    assert_eq!(
        alice.journal.sync_status().unwrap().ops_received,
        0,
        "no session"
    );

    let op = pollster::block_on(quinn.journal.operations())
        .unwrap()
        .remove(0);
    // Its header names persona Q: refused before any lookup, and again once
    // the board lists it under Q.
    let refused = alice.journal.accept(&op).await.unwrap_err();
    assert!(refused.contains("wrong-persona"), "{refused}");
    assert!(alice.mesh.store().accept(MESH, &presented).await.unwrap());
    assert_eq!(
        alice.mesh.writers().persona_of(&quinn.author.public_key()),
        Some(public(Q))
    );
    let refused = alice.journal.accept(&op).await.unwrap_err();
    assert!(refused.contains("wrong-persona"), "{refused}");
    leave(vec![alice, quinn]).await;
}

/// d: a run by an author no document lists yet is refused as unlisted and
/// admitted once the documents arrive, with no restart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unlisted_writer_is_admitted_once_its_documents_arrive() {
    let ring = persona(P, CREATED, &[seeds(ALICE, 121), seeds(BOB, 124)]);
    let accepted = Accepted::new([public(P)]);
    let alice = listed(&ring[0], 123, &accepted, "device-a").await;
    let bob = listed(&ring[1], 126, &accepted, "device-b").await;
    introduce(&alice, &bob).await;
    append(&bob, "from-b");
    let refused = tokio::time::timeout(SOON, async {
        while !alice.journal.unlisted.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    });
    assert!(
        refused.await.is_ok(),
        "refused as unlisted, waiting for the directory"
    );
    assert!(
        !reads(&alice, "from-b", QUIET).await,
        "not read while unlisted"
    );
    assert_eq!(
        alice.mesh.writers().persona_of(&bob.author.public_key()),
        None
    );

    bob.mesh
        .author(&bob.author, &ring[1].presented())
        .await
        .unwrap();
    assert!(reads(&alice, "from-b", SOON).await, "admitted once listed");
    leave(vec![alice, bob]).await;
}

/// e: a device its persona drops loses its journal session when it loses
/// its mesh session (D67, D70). Positive control: a run crossed first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dropped_device_loses_its_journal_session_with_its_mesh_session() {
    let ring = persona(P, CREATED, &[seeds(ALICE, 121), seeds(BOB, 124)]);
    let accepted = Accepted::new([public(P)]);
    let alice = listed(&ring[0], 123, &accepted, "device-a").await;
    let bob = listed(&ring[1], 126, &accepted, "device-b").await;
    introduce(&alice, &bob).await;
    for (device, documents) in [(&alice, &ring[0]), (&bob, &ring[1])] {
        device
            .mesh
            .author(&device.author, &documents.presented())
            .await
            .unwrap();
    }
    append(&alice, "first");
    assert!(reads(&bob, "first", SOON).await, "bob is in session");
    assert_eq!(journal_closed(&alice), 0);

    let alone = &persona(P, LATER, &[seeds(ALICE, 121)])[0];
    alice
        .mesh
        .author(&alice.author, &alone.presented())
        .await
        .unwrap();
    assert!(
        alice.mesh.sync_status().closed_by_rejudge >= 1,
        "mesh session closed"
    );
    assert!(
        journal_closed(&alice) >= 1,
        "journal session closed with it"
    );
    append(&alice, "second");
    assert!(
        !reads(&bob, "second", QUIET).await,
        "nothing more reaches bob"
    );
    leave(vec![alice, bob]).await;
}

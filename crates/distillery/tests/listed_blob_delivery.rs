// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A job's input is fetched from a poster listed in its persona's documents,
//! at the poster's carrier key (persona document D45, D53).
//!
//! As `mesh_host_blob_delivery`, which runs the same job between attested
//! devices, except that each device here signs with its author key and binds
//! its transport from a separate carrier key. Bob can only aim the fetch once
//! Alice's documents reach his board, and he aims it at her carrier.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use distillery::mesh_host::{
    HostConfig, ManualClock, MeshHost, ObservedConditions, Step, TransportBlobSpace,
    TransportCourier,
};
use mesh::persona_fixtures::{CREATED, ListedDevice, Seeds, key, persona};
use mesh::resources::DelayedResource;
use mesh::spec::{DeterminismClass, JobSpec};
use mesh::{
    DevicePolicy, HostFacts, JobId, JobState, LeasePolicy, LeaseTerms, MeshEvent, MeshStore, ResourceId,
    ResourceRegistry, SyncedMesh,
};
use muniment::MemoryBackend;
use transport::{BlobStore, IrohTransport, PeerID, Transport};

const MESH: [u8; 32] = [0x4e; 32];
const INPUT: &[u8] = b"the bytes only the listed poster holds";
const EXACT: LeasePolicy = LeasePolicy { max_skew_ms: 0 };

type Host = MeshHost<MemoryBackend>;

struct Device {
    listed: ListedDevice,
    blobs: Arc<BlobStore>,
    transport: Arc<murm_sync::IrohOverlay>,
}

impl Device {
    async fn bind(listed: ListedDevice, carrier_seed: u8) -> Self {
        let blobs = Arc::new(BlobStore::new());
        let carrier = IrohTransport::builder(&key(carrier_seed))
            .blobs(&blobs)
            .bind()
            .await
            .expect("bind");
        assert_eq!(carrier.local_peer_id().to_bytes(), listed.carrier);
        let transport = murm_sync::IrohOverlay::builder()
            .gossip()
            .mount(Arc::new(carrier))
            .await
            .expect("mount");
        Self {
            listed,
            blobs,
            transport: Arc::new(transport),
        }
    }

    fn peer_id(&self) -> PeerID {
        PeerID::from_bytes(&self.listed.carrier).unwrap()
    }

    async fn into_host(self, policy: DevicePolicy) -> (Host, Arc<TransportBlobSpace>) {
        let (endpoint, gossip) = self.transport.space_parts().expect("sync parts");
        let synced = SyncedMesh::join(&endpoint, &gossip, MeshStore::in_memory(), MESH)
            .await
            .expect("join");
        let space = Arc::new(TransportBlobSpace::for_mesh(self.blobs.clone(), MESH));
        let mut config = HostConfig::supervised(space.clone());
        let mut registry = ResourceRegistry::new();
        registry
            .register(Arc::new(DelayedResource::new(8, 0)))
            .unwrap();
        config.registry = registry;
        config.courier = Arc::new(TransportCourier::for_mesh(
            self.transport.carrier().clone(),
            self.blobs,
            MESH,
        ));
        config.clock = Arc::new(ManualClock::at(1_000));
        config.conditions = Arc::new(ObservedConditions::spare());
        config.facts = HostFacts::cpu(4096);
        config.policy = policy;
        config.lease = EXACT;
        let host = MeshHost::new(synced, self.listed.author.clone(), config);
        host.synced()
            .author(&self.listed.author, &self.listed.presented())
            .await
            .expect("present documents");
        (host, space)
    }
}

async fn tick(alice: &mut Host, bob: &mut Host) -> (Vec<Step>, Vec<Step>) {
    let a = alice.tick().await.expect("alice ticks");
    let b = bob.tick().await.expect("bob ticks");
    tokio::time::sleep(Duration::from_millis(40)).await;
    (a, b)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_blob_is_fetched_from_a_listed_poster_at_its_carrier_key() {
    let seeds = |tag, base| Seeds {
        tag,
        document: base,
        author: base + 1,
        carrier: base + 2,
    };
    let mut ring = persona(
        90,
        CREATED,
        &[seeds("aaaaaaaaaaaaaaaa", 91), seeds("bbbbbbbbbbbbbbbb", 94)],
    )
    .into_iter();
    let alice_device = Device::bind(ring.next().unwrap(), 93).await;
    let bob_device = Device::bind(ring.next().unwrap(), 96).await;

    let (alice_peer, bob_peer) = (alice_device.peer_id(), bob_device.peer_id());
    let overlay = murm_sync::sync_overlay_topic(MESH);
    for (from, to, peer) in [
        (&alice_device, &bob_device, bob_peer),
        (&bob_device, &alice_device, alice_peer),
    ] {
        let addr = to.transport.endpoint_addr().await.unwrap();
        from.transport.add_peer(addr).await.unwrap();
        from.transport.set_topics(peer, &[overlay]).await.unwrap();
    }

    let alice_author = alice_device.listed.author.clone();
    let alice_carrier = alice_device.listed.carrier;
    let bob_author = bob_device.listed.author_key();
    assert_ne!(alice_author.public_key(), alice_carrier);

    let _overlays = [alice_device.transport.clone(), bob_device.transport.clone()];
    let abstaining = DevicePolicy {
        allowed_resources: BTreeSet::from([ResourceId::parse("mesh.echo/v1").unwrap()]),
        ..DevicePolicy::permissive()
    };
    let (mut alice, alice_blobs) = alice_device.into_host(abstaining).await;
    let (mut bob, bob_blobs) = bob_device.into_host(DevicePolicy::permissive()).await;

    let input = alice_blobs.put(INPUT).await.expect("alice stages the input");
    assert!(!bob_blobs.has(&input).await, "bob has never seen these bytes");

    let spec = JobSpec::simple(
        ResourceId::parse("mesh.delayed/v1").unwrap(),
        "payload",
        input.clone(),
        "result",
        64,
        DeterminismClass::Exact,
    )
    .leased(LeaseTerms::new(600_000, 60_000));
    let posted = alice
        .synced()
        .author(
            &alice_author,
            &MeshEvent::JobPostedV2 {
                spec: Box::new(spec),
                nonce: 1,
                at_ms: 1_000,
            },
        )
        .await
        .expect("alice posts");
    let id = JobId(*posted.hash.as_bytes());

    let mut delivered = None;
    let mut completed = false;
    for _ in 0..250 {
        let (_, b) = tick(&mut alice, &mut bob).await;
        for step in &b {
            match step {
                Step::Delivered { blob, from, .. } if *blob == input => delivered = Some(*from),
                Step::Completed { lease: Some(_), .. } => completed = true,
                _ => {},
            }
        }
        if completed {
            break;
        }
    }
    assert!(completed, "bob completes the job");
    assert_eq!(
        delivered,
        Some(alice_carrier),
        "bob fetched from alice's carrier key, not her author key"
    );
    assert_eq!(
        mesh::BlobSource::fetch(&*bob_blobs, &input).await.unwrap(),
        Some(INPUT.to_vec())
    );

    // The result converges back to the poster, attributed to bob's author.
    let mut converged = false;
    for _ in 0..250 {
        tick(&mut alice, &mut bob).await;
        let board = alice.synced().board().await.unwrap();
        if board.job(id).is_some_and(|job| {
            matches!(job.state, JobState::Committed { winner, .. } if winner == bob_author)
        }) {
            converged = true;
            break;
        }
    }
    assert!(converged, "the completion reached alice");
}

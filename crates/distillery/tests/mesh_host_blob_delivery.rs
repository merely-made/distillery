// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Gate H1's receipt: a job runs on a device that never had its inputs.
//!
//! Two supervised hosts with **disjoint** blob stores. Alice posts a job naming
//! bytes only she holds; Bob claims it, takes the lease, works out who to ask,
//! pulls the blob over the transport, and finishes. Nothing is staged on Bob in
//! advance — the assertion that he did not hold it is made before he starts.
//!
//! A mesh operation is signed by a key derived under `mesh-author`, and since
//! the vault lock plan's ruling 92 that author key is also the device's
//! transport address, so Bob dials the poster by the key that signed the job.
//! `DeviceAttested` still publishes the master-signed statement binding each
//! authoring key to its persona, and the board lists the attested devices a
//! blob may come from.

use std::sync::Arc;
use std::time::Duration;

use distillery::mesh_host::{
    HostConfig, ManualClock, MeshHost, ObservedConditions, Step, TransportBlobSpace,
    TransportCourier,
};
use mesh::resources::DelayedResource;
use mesh::spec::{DeterminismClass, JobSpec};
use mesh::{
    DevicePolicy, HostFacts, JobId, JobState, LeasePolicy, LeaseTerms, MESH_AUTHOR_SALT, MeshEvent,
    MeshStore, ResourceId, ResourceRegistry, SyncedMesh,
};
use muniment::MemoryBackend;
use personae::{Ed25519Keypair, IdentityProvider, InMemoryProvider};
use proofs::BlobRef;
use std::collections::BTreeSet;
use transport::{BlobStore, IrohTransport};

const MESH: [u8; 32] = [0x4d; 32];
const UNITS: u64 = 8;
const INPUT: &[u8] = b"the bytes only the poster holds";
const EXACT: LeasePolicy = LeasePolicy { max_skew_ms: 0 };

type Host = MeshHost<MemoryBackend>;

struct Device {
    provider: InMemoryProvider,
    keypair: Ed25519Keypair,
    blobs: Arc<BlobStore>,
    transport: Arc<murm_sync::IrohOverlay>,
}

impl Device {
    async fn bind(seed: u8) -> Self {
        let provider = InMemoryProvider::from_seed([seed; 32]);
        let keypair = provider.derive_keypair(MESH_AUTHOR_SALT).unwrap();
        let blobs = Arc::new(BlobStore::new());
        let transport = murm_sync::IrohOverlay::builder()
            .gossip()
            .mount(Arc::new(
                IrohTransport::builder_for(&provider.derived_keypair(MESH_AUTHOR_SALT).unwrap())
                    .blobs(&blobs)
                    .bind()
                    .await
                    .expect("bind"),
            ))
            .await
            .expect("bind");
        Self {
            provider,
            keypair,
            blobs,
            transport: Arc::new(transport),
        }
    }

    /// The transport address: the mesh author key (ruling 92).
    fn peer_id(&self) -> transport::PeerID {
        transport::PeerID::from_public_key(self.keypair.public_key())
    }

    async fn into_host(
        self,
        clock: Arc<ManualClock>,
        policy: DevicePolicy,
    ) -> (Host, Arc<TransportBlobSpace>) {
        let (endpoint, gossip) = self.transport.space_parts().expect("sync parts");
        let synced = SyncedMesh::join(&endpoint, &gossip, MeshStore::in_memory(), MESH)
            .await
            .expect("join");

        // One store: the same iroh-blobs store the transport's router serves is
        // the space the restricted namespace reads from.
        let space = Arc::new(TransportBlobSpace::for_mesh(self.blobs.clone(), MESH));
        let mut config = HostConfig::supervised(space.clone());
        config.registry = registry();
        config.courier = Arc::new(TransportCourier::for_mesh(
            self.transport.carrier().clone(),
            self.blobs,
            MESH,
        ));
        config.clock = clock;
        config.conditions = Arc::new(ObservedConditions::spare());
        config.facts = HostFacts::cpu(4096);
        config.policy = policy;
        config.lease = EXACT;

        let host = MeshHost::new(synced, mesh::MeshAuthor::in_process(&self.keypair), config);
        host.announce(self.provider.attest_derived_key(MESH_AUTHOR_SALT).unwrap())
            .await
            .expect("announce");
        (host, space)
    }
}

fn registry() -> ResourceRegistry {
    let mut registry = ResourceRegistry::new();
    registry
        .register(Arc::new(DelayedResource::new(UNITS, 0)))
        .unwrap();
    registry
}

fn leased_spec(input: BlobRef) -> JobSpec {
    JobSpec::simple(
        ResourceId::parse("mesh.delayed/v1").unwrap(),
        "payload",
        input,
        "result",
        64,
        DeterminismClass::Exact,
    )
    .leased(LeaseTerms::new(600_000, 60_000))
}

/// A device that will not take this job, so the poster does not race the worker
/// it is trying to hand the job to.
fn abstaining() -> DevicePolicy {
    DevicePolicy {
        allowed_resources: BTreeSet::from([ResourceId::parse("mesh.echo/v1").unwrap()]),
        ..DevicePolicy::permissive()
    }
}

async fn pump(
    alice: &mut Host,
    bob: &mut Host,
    what: &str,
    mut done: impl FnMut(&[Step], &[Step]) -> bool,
) -> (Vec<Step>, Vec<Step>) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..250 {
        a.extend(alice.tick().await.expect("alice ticks"));
        b.extend(bob.tick().await.expect("bob ticks"));
        if done(&a, &b) {
            return (a, b);
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    panic!("timed out waiting for: {what}\nalice: {a:#?}\nbob: {b:#?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_worker_runs_a_job_whose_inputs_it_never_held() {
    let clock = Arc::new(ManualClock::at(1_000));
    let alice_device = Device::bind(80).await;
    let bob_device = Device::bind(81).await;

    // Cross-register so each transport can dial the other.
    let (alice_peer, bob_peer) = (alice_device.peer_id(), bob_device.peer_id());
    let overlay = murm_sync::sync_overlay_topic(MESH);
    alice_device
        .transport
        .add_peer(bob_device.transport.endpoint_addr().await.unwrap())
        .await
        .unwrap();
    alice_device
        .transport
        .set_topics(bob_peer, &[overlay])
        .await
        .unwrap();
    bob_device
        .transport
        .add_peer(alice_device.transport.endpoint_addr().await.unwrap())
        .await
        .unwrap();
    bob_device
        .transport
        .set_topics(alice_peer, &[overlay])
        .await
        .unwrap();

    let alice_master = alice_device.provider.master_public_key().to_bytes();
    let alice_kp = alice_device.keypair.clone();
    let alice_me = alice_kp.public_key().to_bytes();
    let bob_me = bob_device.keypair.public_key().to_bytes();

    // The overlays outlive the hosts: gossip finds each lane's peers.
    let _overlays = [alice_device.transport.clone(), bob_device.transport.clone()];
    let (mut alice, alice_blobs) = alice_device.into_host(clock.clone(), abstaining()).await;
    let (mut bob, bob_blobs) = bob_device
        .into_host(clock.clone(), DevicePolicy::permissive())
        .await;

    // Only Alice holds the input. This is the whole premise, so assert it.
    let input = alice_blobs
        .put(INPUT)
        .await
        .expect("alice stages the input");
    assert_eq!(input, BlobRef::blake3(INPUT));
    assert!(alice_blobs.has(&input).await);
    assert!(
        !bob_blobs.has(&input).await,
        "bob has never seen these bytes"
    );

    let posted = alice
        .synced()
        .author(
            &mesh::MeshAuthor::in_process(&alice_kp),
            &MeshEvent::JobPostedV2 {
                spec: Box::new(leased_spec(input.clone())),
                nonce: 1,
                at_ms: 1_000,
            },
        )
        .await
        .expect("alice posts");
    let id = JobId(*posted.hash.as_bytes());

    // The directory has to resolve before a fetch can be aimed anywhere.
    let mut resolved = None;
    for _ in 0..250 {
        alice.tick().await.expect("alice ticks");
        bob.tick().await.expect("bob ticks");
        resolved = bob
            .synced()
            .board()
            .await
            .unwrap()
            .devices()
            .master_of(&alice_me);
        if resolved.is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    assert_eq!(
        resolved,
        Some(alice_master),
        "bob learns which persona alice's mesh author acts for"
    );
    assert_eq!(
        alice_peer.to_bytes(),
        alice_me,
        "and dials her by that author key itself (ruling 92)"
    );

    let (_, b) = pump(&mut alice, &mut bob, "bob completes the job", |_, b| {
        b.iter()
            .any(|s| matches!(s, Step::Completed { lease: Some(_), .. }))
    })
    .await;
    assert!(
        b.iter()
            .any(|s| matches!(s, Step::Granted { epoch: 0, .. })),
        "bob took the lease before fetching: {b:#?}"
    );

    // He has the bytes now, and they are the right bytes.
    assert!(
        bob_blobs.has(&input).await,
        "the input arrived over the transport"
    );
    assert_eq!(
        mesh::BlobSource::fetch(&*bob_blobs, &input).await.unwrap(),
        Some(INPUT.to_vec())
    );

    // And the result converges back to the poster.
    let mut converged = false;
    for _ in 0..250 {
        alice.tick().await.expect("alice ticks");
        bob.tick().await.expect("bob ticks");
        if alice
            .synced()
            .board()
            .await
            .unwrap()
            .job(id)
            .is_some_and(|job| job.state.is_terminal())
        {
            converged = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    assert!(converged, "the completion reached alice");

    for (host, who) in [(&alice, "alice"), (&bob, "bob")] {
        let board = host.synced().board().await.unwrap();
        let job = board.job(id).expect("the job is known");
        assert!(
            matches!(job.state, JobState::Committed { winner, .. } if winner == bob_me),
            "{who} attributes the result to bob: {:?}",
            job.state
        );
    }
}

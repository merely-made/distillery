// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A listed device's keys from custody (persona document D3, D4, D52, D56,
//! D60): installed authorities opened over an in-process custody bind
//! their carrier keys, author in custody, present their documents, and
//! keep running while custody is locked.

#[path = "support/custody.rs"]
mod custody;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use custody::InProcessCustody;
use distillery::mesh_host::discovery::DiscoveryPlan;
use distillery::mesh_host::{
    HostConfig, ManualClock, ObservedConditions, Step, TransportBlobSpace, TransportCourier,
};
use distillery::mesh_custody::CustodyError;
use distillery::{
    InstalledAuthority, InstalledError, ResidentAuthority, ResidentReceipt, ResidentSettings,
};
use mesh::persona_fixtures::{CREATED, ListedDevice, Seeds, key, persona, public};
use mesh::resources::DelayedResource;
use mesh::spec::{DeterminismClass, JobSpec};
use mesh::{
    AvailabilityPolicy, DevicePolicy, ErasurePolicy, HostFacts, JobId, JobState, KeepBound,
    LeasePolicy, LeaseTerms, MeshAuthor, MeshEvent, MeshRetentionPolicy, MeshStore, PayloadRule,
    PolicyRevision, ResourceId, ResourceRegistry,
};
use muniment::RedbBackend;
use personae::vault::ProfileId;
use transport::{PeerID, Transport};

type Resident = ResidentAuthority<RedbBackend>;

const MASTER: u8 = 70;
const INPUT: &[u8] = b"bytes only the first device holds";

fn seeds(tag: &'static str, base: u8) -> Seeds {
    Seeds {
        tag,
        document: base,
        author: base + 1,
        carrier: base + 2,
    }
}

const ALICE: &str = "aaaaaaaaaaaaaaaa";
const BOB: &str = "bbbbbbbbbbbbbbbb";

fn ring(created: &str) -> Vec<ListedDevice> {
    persona(MASTER, created, &[seeds(ALICE, 71), seeds(BOB, 74)])
}

/// An installed authority over `custody` in a fresh data root.
fn open(root: &std::path::Path, custody: Arc<InProcessCustody>) -> InstalledAuthority {
    InstalledAuthority::configure(root, ProfileId("mesh".into())).unwrap();
    InstalledAuthority::open_custody(root, custody, "held in process").unwrap()
}

/// Bind a resident on loopback with a delayed resource, a manual clock and
/// the courier; `policy` decides what it runs.
async fn bind(
    authority: InstalledAuthority,
    policy: DevicePolicy,
    maintenance: Option<Duration>,
) -> Resident {
    let clock = Arc::new(ManualClock::at(1_000));
    try_bind(authority, policy, maintenance, clock, None)
        .await
        .expect("bind over custody")
}

/// [`bind`] with the clock and the listen port chosen, and the refusal kept.
async fn try_bind(
    authority: InstalledAuthority,
    policy: DevicePolicy,
    maintenance: Option<Duration>,
    clock: Arc<ManualClock>,
    port: Option<u16>,
) -> Result<Resident, InstalledError> {
    let mesh_id = authority.personal_mesh_id().unwrap();
    let author = authority.mesh_author().unwrap().public_key();
    let paths = authority.paths(mesh_id);
    paths.prepare().unwrap();
    let retention = MeshRetentionPolicy {
        revision: PolicyRevision(mesh_id),
        checkpoint_authority: author,
        retired_authorities: Vec::new(),
        availability: AvailabilityPolicy {
            promised_floor: KeepBound::Forever,
        },
        erasure: ErasurePolicy {
            privacy_ceiling: KeepBound::UntilCheckpoint,
            terminal_job_payload: PayloadRule::EraseTerminalAtCheckpoint,
        },
        lease: LeasePolicy { max_skew_ms: 0 },
    };
    let store = MeshStore::at_path_with_retention(paths.mesh_store_path(), retention).unwrap();
    let settings = ResidentSettings {
        tick_every: Duration::from_millis(20),
        maintenance_every: maintenance,
        blob_gc_every: Duration::from_secs(3600),
        retention: distillery::RetentionSettings::default(),
        bind: transport::BindIps::LOOPBACK,
        redial_ceiling: murm_sync::REDIAL_CEILING,
    };
    authority
        .bind_resident_discovering(
            mesh_id,
            store,
            settings,
            mesh::Accepted::default(),
            DiscoveryPlan::off(),
            port,
            move |space: Arc<TransportBlobSpace>, transport| {
                let mut config = HostConfig::supervised(space.clone());
                let mut registry = ResourceRegistry::new();
                registry
                    .register(Arc::new(DelayedResource::new(8, 0)))
                    .unwrap();
                config.registry = registry;
                config.courier = Arc::new(TransportCourier::for_mesh(
                    transport,
                    space.store().clone(),
                    mesh_id,
                ));
                config.clock = clock;
                config.conditions = Arc::new(ObservedConditions::spare());
                config.facts = HostFacts::cpu(4096);
                config.policy = policy;
                config.lease = LeasePolicy { max_skew_ms: 0 };
                config
            },
        )
        .await
}

fn carrier(resident: &Resident) -> [u8; 32] {
    resident.transport().carrier().local_peer_id().to_bytes()
}

fn delayed_job(input: mesh::BlobRef) -> JobSpec {
    JobSpec::simple(
        ResourceId::parse("mesh.delayed/v1").unwrap(),
        "payload",
        input,
        "result",
        64,
        DeterminismClass::Exact,
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_listed_devices_of_one_persona_exchange_operations_and_a_blob() {
    let devices = ring(CREATED);
    let alice_custody = Arc::new(InProcessCustody::new(MASTER, seeds(ALICE, 71), &devices[0]));
    let bob_custody = Arc::new(InProcessCustody::new(MASTER, seeds(BOB, 74), &devices[1]));
    let (alice_root, bob_root) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let alice_authority = open(alice_root.path(), alice_custody);
    let bob_authority = open(bob_root.path(), bob_custody);

    // D56: both devices name one mesh, and neither holds the master.
    let mesh_id = alice_authority.personal_mesh_id().unwrap();
    assert_eq!(bob_authority.personal_mesh_id().unwrap(), mesh_id);
    let alice_author: MeshAuthor = alice_authority.mesh_author().unwrap();
    assert_eq!(alice_author.persona(), Some(public(MASTER)));
    let bob_author = bob_authority.mesh_author().unwrap().public_key();

    let abstaining = DevicePolicy {
        allowed_resources: BTreeSet::from([ResourceId::parse("mesh.echo/v1").unwrap()]),
        ..DevicePolicy::permissive()
    };
    let mut alice = bind(alice_authority, abstaining, None).await;
    let mut bob = bind(bob_authority, DevicePolicy::permissive(), None).await;

    // Each transport binds its carrier key, not its author key.
    assert_eq!(carrier(&alice), devices[0].carrier);
    assert_eq!(carrier(&bob), devices[1].carrier);
    assert_ne!(carrier(&alice), alice_author.public_key());
    assert_eq!(alice.authority().host().me(), alice_author.public_key());

    // Control: before they meet, Bob's board knows only himself.
    let board = bob.authority().board().await.unwrap();
    assert_eq!(board.devices().master_of(&bob_author), Some(public(MASTER)));
    assert_eq!(board.devices().master_of(&alice_author.public_key()), None);

    let overlay = murm_sync::sync_overlay_topic(mesh_id);
    for (from, to) in [(&alice, &bob), (&bob, &alice)] {
        let peer = PeerID::from_bytes(&carrier(to)).unwrap();
        from.transport()
            .add_peer(to.transport().endpoint_addr().await.unwrap())
            .await
            .unwrap();
        from.transport().set_topics(peer, &[overlay]).await.unwrap();
    }

    let space = alice.storage().space();
    let input = space.put(INPUT).await.expect("alice stages the input");
    let posted = alice
        .authority()
        .host()
        .synced()
        .author(
            &alice_author,
            &MeshEvent::JobPostedV2 {
                spec: Box::new(delayed_job(input.clone())),
                nonce: 1,
                at_ms: 1_000,
            },
        )
        .await
        .expect("alice posts in custody");
    let job = JobId(*posted.hash.as_bytes());

    let (mut delivered, mut committed) = (None, false);
    for _ in 0..400 {
        for step in bob.authority_mut().tick().await.expect("bob ticks") {
            if let Step::Delivered { blob, from, .. } = step
                && blob == input
            {
                delivered = Some(from);
            }
        }
        alice.authority_mut().tick().await.expect("alice ticks");
        let board = alice.authority().board().await.unwrap();
        if board.job(job).is_some_and(|j| {
            matches!(j.state, JobState::Committed { winner, .. } if winner == bob_author)
        }) {
            committed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(committed, "bob's result reached alice, under bob's author");
    assert_eq!(delivered, Some(devices[0].carrier), "fetched at alice's carrier");

    // Both authors resolve to the persona on each board.
    for resident in [&alice, &bob] {
        let board = resident.authority().board().await.unwrap();
        for author in [alice_author.public_key(), bob_author] {
            assert_eq!(board.devices().master_of(&author), Some(public(MASTER)));
            assert!(board.devices().is_listed(&author));
        }
    }
    alice.shutdown().await.unwrap();
    bob.shutdown().await.unwrap();
}

/// How many operations in the store `author` signed.
async fn own_ops(resident: &Resident, author: [u8; 32]) -> usize {
    let synced = resident.authority().host().synced();
    let ops = synced.store().ops(synced.mesh_id()).await.unwrap();
    ops.iter()
        .filter(|op| op.header.verifying_key.as_bytes() == &author)
        .count()
}

/// Run the resident loop until `done` holds for the receipts so far, or
/// ten seconds pass.
async fn run(
    resident: &mut Resident,
    done: impl Fn(&[ResidentReceipt]) -> bool,
) -> Vec<ResidentReceipt> {
    let mut receipts = Vec::new();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let mut stop_tx = Some(stop_tx);
    resident
        .run_until(
            async move {
                tokio::select! {
                    _ = stop_rx => {}
                    _ = tokio::time::sleep(Duration::from_secs(10)) => {}
                }
            },
            |receipt| {
                receipts.push(receipt);
                if done(&receipts) {
                    stop_tx.take().map(|tx| tx.send(()));
                }
            },
        )
        .await
        .expect("the resident keeps running");
    receipts
}

fn refusals(receipts: &[ResidentReceipt]) -> usize {
    steps(receipts)
        .iter()
        .filter(|s| matches!(s, Step::AuthoringRefused { .. }))
        .count()
}

fn presented_failed(receipts: &[ResidentReceipt]) -> bool {
    receipts
        .iter()
        .any(|r| matches!(r, ResidentReceipt::PresentFailed { .. }))
}

fn presented(receipts: &[ResidentReceipt]) -> bool {
    receipts
        .iter()
        .any(|r| matches!(r, ResidentReceipt::DevicePresented))
}

fn claimed(receipts: &[ResidentReceipt]) -> bool {
    steps(receipts)
        .iter()
        .any(|s| matches!(s, Step::Claimed { .. }))
}

fn steps(receipts: &[ResidentReceipt]) -> Vec<Step> {
    receipts
        .iter()
        .flat_map(|receipt| match receipt {
            ResidentReceipt::Tick { steps } => steps.clone(),
            _ => Vec::new(),
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_locked_custodian_signs_nothing_and_the_host_authors_again_at_unlock() {
    let devices = ring(CREATED);
    let custody = Arc::new(InProcessCustody::new(MASTER, seeds(BOB, 74), &devices[1]));
    let root = tempfile::tempdir().unwrap();
    let authority = open(root.path(), custody.clone());
    let me = authority.mesh_author().unwrap().public_key();
    let mut resident = bind(
        authority,
        DevicePolicy::permissive(),
        Some(Duration::from_millis(100)),
    )
    .await;
    assert_eq!(own_ops(&resident, me).await, 1, "presented at start");

    // A job by another author, waiting to be claimed.
    let input = resident.storage().space().put(INPUT).await.unwrap();
    let poster = MeshAuthor::in_process(&key(9));
    resident
        .authority()
        .host()
        .synced()
        .author(
            &poster,
            &MeshEvent::JobPostedV2 {
                spec: Box::new(delayed_job(input)),
                nonce: 1,
                at_ms: 1_000,
            },
        )
        .await
        .unwrap();

    custody.lock();
    // Newer documents while locked: presenting them is refused too.
    custody.hold(&ring("2026-12-09T00:00:00Z")[1]);
    let locked = run(&mut resident, |r| refusals(r) >= 3 && presented_failed(r)).await;
    let refused = refusals(&locked);
    assert!(refused >= 3, "each attempt to author is refused and reported");
    assert!(custody.refused() >= refused, "the signer was asked each time");
    assert!(!claimed(&locked));
    assert!(presented_failed(&locked), "presenting while locked is refused and reported");
    assert!(
        !locked
            .iter()
            .any(|r| matches!(r, ResidentReceipt::SupervisorFailed { .. }))
    );
    assert_eq!(own_ops(&resident, me).await, 1, "the board gained nothing of its own");

    // Positive control: the same host, unlocked, claims and presents.
    custody.unlock();
    let unlocked = run(&mut resident, |r| claimed(r) && presented(r)).await;
    assert!(claimed(&unlocked), "it authors again at unlock");
    assert!(presented(&unlocked), "the changed documents are presented at unlock");
    assert!(own_ops(&resident, me).await > 2, "the board gains its operations");
    // Unchanged documents are not presented again.
    assert!(!resident.present_if_changed().await.unwrap());
    resident.shutdown().await.unwrap();
}

/// A port nothing holds right now.
fn free_port() -> u16 {
    let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    socket.local_addr().unwrap().port()
}

/// Persona document D62: a host custody does not answer binds nothing, so
/// it can wait and bind later on the same root and port.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_host_custody_does_not_answer_binds_nothing_and_binds_cleanly_later() {
    let devices = ring(CREATED);
    let custody = Arc::new(InProcessCustody::new(MASTER, seeds(BOB, 74), &devices[1]));
    let root = tempfile::tempdir().unwrap();
    let port = free_port();
    let attempt = || {
        let authority = open(root.path(), custody.clone());
        let clock = Arc::new(ManualClock::at(1_000));
        try_bind(authority, DevicePolicy::permissive(), None, clock, Some(port))
    };

    // Locked: the carrier key is not released, so nothing binds.
    custody.lock();
    let locked = attempt().await;
    assert!(matches!(
        locked,
        Err(InstalledError::Custody(CustodyError::Locked))
    ));

    // The carrier key released but no signature: the host binds, cannot
    // present, and is closed again.
    custody.unlock();
    custody.refuse_signing(true);
    assert!(matches!(attempt().await, Err(InstalledError::Present(_))));

    // Positive control: the same root and port bind once custody answers,
    // so the refused attempts left nothing bound or open.
    custody.refuse_signing(false);
    let resident = attempt().await.unwrap_or_else(|e| panic!("binds later: {e}"));
    let me = resident.authority().host().me();
    assert_eq!(own_ops(&resident, me).await, 1, "presented at start");
    resident.shutdown().await.unwrap();
}

const HEARTBEAT_MS: u64 = 1_000;

/// A host running a leased job another author posted, with custody locked
/// the moment the run started. Nothing is reaped between ticks, so the
/// run's completion is still unsigned.
async fn locked_mid_run(
    custody: &Arc<InProcessCustody>,
    root: &std::path::Path,
    clock: Arc<ManualClock>,
) -> (Resident, JobId) {
    let authority = open(root, custody.clone());
    let mut resident = try_bind(authority, DevicePolicy::permissive(), None, clock, None)
        .await
        .unwrap_or_else(|e| panic!("bind over custody: {e}"));
    let input = resident.storage().space().put(INPUT).await.unwrap();
    let spec = delayed_job(input).leased(LeaseTerms::new(600_000, HEARTBEAT_MS));
    let posted = resident
        .authority()
        .host()
        .synced()
        .author(
            &MeshAuthor::in_process(&key(9)),
            &MeshEvent::JobPostedV2 {
                spec: Box::new(spec),
                nonce: 1,
                at_ms: 1_000,
            },
        )
        .await
        .unwrap();
    for _ in 0..50 {
        let steps = resident.authority_mut().tick().await.unwrap();
        if steps.iter().any(|s| matches!(s, Step::Started { .. })) {
            custody.lock();
            return (resident, JobId(*posted.hash.as_bytes()));
        }
    }
    panic!("the run never started");
}

/// Tick until one tick's steps satisfy `seen`.
async fn tick_until(resident: &mut Resident, seen: impl Fn(&[Step]) -> bool) -> Vec<Step> {
    for _ in 0..300 {
        let steps = resident.authority_mut().tick().await.expect("it keeps running");
        if seen(&steps) {
            return steps;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the awaited step never came");
}

fn refused(steps: &[Step]) -> bool {
    steps
        .iter()
        .any(|s| matches!(s, Step::AuthoringRefused { .. }))
}

async fn committed_by_me(resident: &Resident, job: JobId) -> bool {
    let me = resident.authority().host().me();
    let board = resident.authority().board().await.unwrap();
    board
        .job(job)
        .is_some_and(|j| matches!(j.state, JobState::Committed { winner, .. } if winner == me))
}

/// Persona document D61: what a run earned while custody was locked is
/// kept, and authored at unlock while its lease still stands.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_run_that_finishes_while_custody_is_locked_is_authored_at_unlock() {
    let devices = ring(CREATED);
    let custody = Arc::new(InProcessCustody::new(MASTER, seeds(BOB, 74), &devices[1]));
    let root = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::at(1_000));
    let (mut resident, job) = locked_mid_run(&custody, root.path(), clock).await;

    // The completion is refused, and refused again: it is kept, not dropped.
    tick_until(&mut resident, refused).await;
    tick_until(&mut resident, refused).await;
    assert!(!committed_by_me(&resident, job).await);

    // The clock has not moved, so the lease stands.
    custody.unlock();
    let done = |steps: &[Step]| {
        steps
            .iter()
            .any(|s| matches!(s, Step::Completed { job: j, lease: Some(_) } if *j == job))
    };
    tick_until(&mut resident, done).await;
    assert!(committed_by_me(&resident, job).await, "authored at unlock");
    resident.shutdown().await.unwrap();
}

/// A lock that outlasts the lease: the kept result is dropped at unlock,
/// as every peer would drop it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_kept_result_whose_lease_lapsed_is_dropped_at_unlock() {
    let devices = ring(CREATED);
    let custody = Arc::new(InProcessCustody::new(MASTER, seeds(BOB, 74), &devices[1]));
    let root = tempfile::tempdir().unwrap();
    let clock = Arc::new(ManualClock::at(1_000));
    let (mut resident, job) = locked_mid_run(&custody, root.path(), clock.clone()).await;
    tick_until(&mut resident, refused).await;

    // No heartbeat was signed for ten intervals; three are allowed.
    clock.advance(10 * HEARTBEAT_MS);
    custody.unlock();
    let settled = |steps: &[Step]| {
        steps
            .iter()
            .any(|s| matches!(s, Step::LeaseLost { .. } | Step::Completed { .. }))
    };
    let steps = tick_until(&mut resident, settled).await;
    assert!(
        steps
            .iter()
            .any(|s| matches!(s, Step::LeaseLost { job: j, .. } if *j == job))
    );
    assert!(!steps.iter().any(|s| matches!(s, Step::Completed { .. })));
    assert!(!committed_by_me(&resident, job).await);
    resident.shutdown().await.unwrap();
}

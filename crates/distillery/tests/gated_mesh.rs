// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The mesh's door (persona document D57, D58, D65 to D67): installed hosts
//! join their mesh behind a gate. Devices of an accepted persona meet;
//! devices of another persona, or attested under another master, get
//! nothing; a device its persona drops is closed, refused, and still
//! refused after the host restarts.

// The lock and signing switches are for other tests.
#[allow(dead_code)]
#[path = "support/custody.rs"]
mod custody;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use custody::InProcessCustody;
use distillery::mesh_host::discovery::DiscoveryPlan;
use distillery::mesh_host::{HostConfig, ManualClock, TransportBlobSpace};
use distillery::{InstalledAuthority, ResidentAuthority, ResidentReceipt, ResidentSettings};
use mesh::persona_fixtures::{CREATED, ListedDevice, Seeds, key, persona, public};
use mesh::spec::{DeterminismClass, JobSpec};
use mesh::{
    Accepted, AvailabilityPolicy, BlobRef, ErasurePolicy, JobId, KeepBound, LeasePolicy,
    MeshAuthor, MeshEvent, MeshRetentionPolicy, MeshStore, PayloadRule, PolicyRevision, ResourceId,
    SyncStatus,
};
use muniment::RedbBackend;
use personae::vault::ProfileId;
use personae::InMemoryProvider;
use transport::Transport;

type Resident = ResidentAuthority<RedbBackend>;

/// Persona P lists Alice and Bob; persona Q lists Quinn.
const P: u8 = 70;
const Q: u8 = 80;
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

fn ring(created: &str) -> Vec<ListedDevice> {
    persona(P, created, &[seeds(ALICE, 71), seeds(BOB, 74)])
}

fn custody_of(master: u8, seeds: Seeds, device: &ListedDevice) -> Arc<InProcessCustody> {
    Arc::new(InProcessCustody::new(master, seeds, device))
}

fn configured(root: &Path) {
    InstalledAuthority::configure(root, ProfileId("mesh".into())).unwrap();
}

/// An installed authority over `custody`.
fn listed(root: &Path, custody: Arc<InProcessCustody>) -> InstalledAuthority {
    configured(root);
    InstalledAuthority::open_custody(root, custody, "held in process").unwrap()
}

/// An installed authority over a master seed: an attested device (D58).
fn attested(root: &Path, master: u8) -> InstalledAuthority {
    configured(root);
    let provider = Arc::new(InMemoryProvider::from_seed([master; 32]));
    InstalledAuthority::open(root, provider, "seed in process").unwrap()
}

/// The personal mesh of persona P, which every host here joins.
fn mesh_of_p() -> [u8; 32] {
    mesh::persona_mesh_id(distillery::DISTILLERY_MESH_CONTEXT, &public(P))
}

/// Bind a resident on loopback on P's mesh behind `accepted`.
async fn bind(authority: InstalledAuthority, accepted: Accepted) -> Resident {
    bind_with(authority, accepted, murm_sync::REDIAL_CEILING).await
}

/// [`bind`] with the door's redial ceiling set.
async fn bind_with(
    authority: InstalledAuthority,
    accepted: Accepted,
    redial_ceiling: Duration,
) -> Resident {
    let mesh_id = mesh_of_p();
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
        maintenance_every: Some(Duration::from_millis(100)),
        blob_gc_every: Duration::from_secs(3600),
        retention: distillery::RetentionSettings::default(),
        bind: transport::BindIps::LOOPBACK,
        redial_ceiling,
    };
    authority
        .bind_resident_discovering(
            mesh_id,
            store,
            settings,
            accepted,
            DiscoveryPlan::off(),
            None,
            move |space: Arc<TransportBlobSpace>, _| {
                let mut config = HostConfig::supervised(space);
                config.clock = Arc::new(ManualClock::at(1_000));
                config
            },
        )
        .await
        .unwrap_or_else(|e| panic!("bind: {e}"))
}

/// Tell each host where the other is, on the mesh's overlay topic.
async fn introduce(a: &Resident, b: &Resident) {
    let overlay = murm_sync::sync_overlay_topic(mesh_of_p());
    for (from, to) in [(a, b), (b, a)] {
        let peer = to.transport().carrier().local_peer_id();
        from.transport()
            .add_peer(to.transport().endpoint_addr().await.unwrap())
            .await
            .unwrap();
        from.transport().set_topics(peer, &[overlay]).await.unwrap();
    }
}

/// Post a job into `resident`'s store, unclaimable here (no host runs its
/// resource), by an author of its own so the operation shows where it went.
async fn post(resident: &Resident, nonce: u64) -> JobId {
    let spec = JobSpec::simple(
        ResourceId::parse("test.unrun/v1").unwrap(),
        "in",
        BlobRef::blake3(b"in"),
        "out",
        64,
        DeterminismClass::Exact,
    );
    let event = MeshEvent::JobPostedV2 {
        spec: Box::new(spec),
        nonce,
        at_ms: 1_000,
    };
    let poster = MeshAuthor::in_process(&key(nonce as u8 + 100));
    let synced = resident.authority().host().synced();
    let op = synced.author(&poster, &event).await.unwrap();
    JobId(*op.hash.as_bytes())
}

/// Whether `resident`'s board holds `job` within `wait`.
async fn sees(resident: &Resident, job: JobId, wait: Duration) -> bool {
    tokio::time::timeout(wait, async {
        while resident
            .authority()
            .board()
            .await
            .unwrap()
            .job(job)
            .is_none()
        {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .is_ok()
}

fn status(resident: &Resident) -> SyncStatus {
    resident.authority().host().synced().sync_status()
}

/// Wait until `resident`'s sync status satisfies `holds`.
async fn until(resident: &Resident, holds: impl Fn(&SyncStatus) -> bool) -> bool {
    tokio::time::timeout(SOON, async {
        while !holds(&status(resident)) {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .is_ok()
}

/// Run the resident loop until a receipt satisfies `wanted`, or ten seconds.
async fn run_until(resident: &mut Resident, wanted: impl Fn(&ResidentReceipt) -> bool) -> bool {
    let mut seen = false;
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let mut stop_tx = Some(stop_tx);
    let stop = async move {
        tokio::select! {
            _ = stop_rx => {}
            _ = tokio::time::sleep(Duration::from_secs(10)) => {}
        }
    };
    resident
        .run_until(stop, |receipt| {
            if wanted(&receipt) {
                seen = true;
                stop_tx.take().map(|tx| tx.send(()));
            }
        })
        .await
        .unwrap();
    seen
}

/// D57: a host of another persona that knows the mesh id gets nothing
/// either way, and the refusal is counted and reported. Positive control:
/// once each opener's rule accepts the other's persona, they converge.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn another_persona_gets_nothing_until_each_rule_accepts_it() {
    let (p_root, q_root) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let alice_custody = custody_of(P, seeds(ALICE, 71), &ring(CREATED)[0]);
    let quinn_doc = &persona(Q, CREATED, &[seeds(QUINN, 81)])[0];
    let quinn_custody = custody_of(Q, seeds(QUINN, 81), quinn_doc);
    let (alice_accepts, quinn_accepts) = (Accepted::default(), Accepted::default());
    let mut alice = bind(listed(p_root.path(), alice_custody), alice_accepts.clone()).await;
    let quinn = bind(listed(q_root.path(), quinn_custody), quinn_accepts.clone()).await;
    introduce(&alice, &quinn).await;

    let (from_alice, from_quinn) = (post(&alice, 1).await, post(&quinn, 2).await);
    assert!(
        until(&alice, |s| s.refused_at_door >= 1).await,
        "alice refuses quinn"
    );
    assert!(
        until(&quinn, |s| s.refused_at_door >= 1).await,
        "quinn refuses alice"
    );
    assert!(
        !sees(&quinn, from_alice, QUIET).await,
        "nothing reaches quinn"
    );
    assert!(
        !sees(&alice, from_quinn, QUIET).await,
        "nothing reaches alice"
    );
    let reported = run_until(&mut alice, |r| {
        matches!(r, ResidentReceipt::DoorActivity { refused_at_door, .. } if *refused_at_door >= 1)
    })
    .await;
    assert!(reported, "the resident reports refusals at the door");

    // Positive control: the same hosts, each accepting the other.
    alice_accepts.replace([public(Q)]);
    quinn_accepts.replace([public(P)]);
    assert!(
        sees(&quinn, from_alice, SOON).await,
        "alice's job reaches quinn"
    );
    assert!(
        sees(&alice, from_quinn, SOON).await,
        "quinn's job reaches alice"
    );
    alice.shutdown().await.unwrap();
    quinn.shutdown().await.unwrap();
}

/// D58, D66: an attested host and a listed host of one persona meet, the
/// attested one admitted on its attestation as a proof.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_attested_host_and_a_listed_host_of_one_persona_converge() {
    let (a_root, b_root) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let master = attested(b_root.path(), P);
    assert_eq!(master.master_public_key(), public(P), "one persona");
    let alice = bind(
        listed(
            a_root.path(),
            custody_of(P, seeds(ALICE, 71), &ring(CREATED)[0]),
        ),
        Accepted::default(),
    )
    .await;
    let seeded = bind(master, Accepted::default()).await;
    introduce(&alice, &seeded).await;

    let (from_alice, from_seeded) = (post(&alice, 1).await, post(&seeded, 2).await);
    assert!(
        sees(&seeded, from_alice, SOON).await,
        "the attested host gets alice's job"
    );
    assert!(
        sees(&alice, from_seeded, SOON).await,
        "alice gets the attested host's job"
    );
    assert_eq!(status(&alice).refused_at_door, 0);
    alice.shutdown().await.unwrap();
    seeded.shutdown().await.unwrap();
}

/// An attested host under another master is refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_attested_host_under_another_master_is_refused() {
    let (a_root, b_root) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let alice = bind(
        listed(
            a_root.path(),
            custody_of(P, seeds(ALICE, 71), &ring(CREATED)[0]),
        ),
        Accepted::default(),
    )
    .await;
    let stranger = bind(attested(b_root.path(), 90), Accepted::default()).await;
    introduce(&alice, &stranger).await;

    let (from_alice, from_stranger) = (post(&alice, 1).await, post(&stranger, 2).await);
    assert!(
        until(&alice, |s| s.refused_at_door >= 1).await,
        "alice refuses it"
    );
    assert!(!sees(&stranger, from_alice, QUIET).await);
    assert!(!sees(&alice, from_stranger, QUIET).await);
    alice.shutdown().await.unwrap();
    stranger.shutdown().await.unwrap();
}

/// D67 end to end, then a restart: the persona's newer document drops Bob;
/// Alice presents it, Bob's session closes, nothing more reaches him, his
/// next door is refused, and after Alice restarts on the same store his old
/// documents are still refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dropped_device_is_closed_and_stays_refused_across_a_restart() {
    let devices = ring(CREATED);
    let (a_root, b_root) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let alice_custody = custody_of(P, seeds(ALICE, 71), &devices[0]);
    let bob_custody = custody_of(P, seeds(BOB, 74), &devices[1]);
    let mut alice = bind(
        listed(a_root.path(), alice_custody.clone()),
        Accepted::default(),
    )
    .await;
    let bob = bind(listed(b_root.path(), bob_custody), Accepted::default()).await;
    introduce(&alice, &bob).await;

    // Positive control: in session, a job crosses.
    let first = post(&alice, 1).await;
    assert!(sees(&bob, first, SOON).await, "bob is admitted");
    assert_eq!(status(&alice).closed_by_rejudge, 0);

    // The newer persona document lists Alice alone; her custody holds it.
    alice_custody.hold(&persona(P, LATER, &[seeds(ALICE, 71)])[0]);
    assert!(
        alice.present_if_changed().await.unwrap(),
        "alice presents it"
    );
    assert!(
        status(&alice).closed_by_rejudge >= 1,
        "bob's session is closed at once"
    );
    let second = post(&alice, 2).await;
    assert!(!sees(&bob, second, QUIET).await, "nothing more reaches bob");
    assert!(
        until(&alice, |s| s.refused_at_door >= 1).await,
        "bob's next door is refused"
    );

    // Restart Alice on the same store and root.
    alice.shutdown().await.unwrap();
    let alice = bind(listed(a_root.path(), alice_custody), Accepted::default()).await;
    introduce(&alice, &bob).await;
    assert!(
        until(&alice, |s| s.refused_at_door >= 1).await,
        "still refused"
    );
    let third = post(&alice, 3).await;
    assert!(
        !sees(&bob, third, QUIET).await,
        "nothing reaches bob after the restart"
    );
    assert_eq!(
        status(&alice).closed_by_rejudge,
        0,
        "refused at the door, not admitted"
    );
    alice.shutdown().await.unwrap();
    bob.shutdown().await.unwrap();
}

/// D71: the resident settings' redial ceiling reaches the mesh's gate, the
/// default as Murm's and a set value as set.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_redial_ceiling_reaches_the_gate() {
    use murm_sync::SpaceGate;

    let ceiling = |resident: &Resident| {
        let gate = resident.authority().host().synced().gate().unwrap().clone();
        SpaceGate::redial_ceiling(&*gate)
    };
    let (a_root, b_root) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let default = bind(attested(a_root.path(), P), Accepted::default()).await;
    assert_eq!(ceiling(&default), murm_sync::REDIAL_CEILING);
    let set = Duration::from_secs(45);
    let overridden = bind_with(attested(b_root.path(), P), Accepted::default(), set).await;
    assert_eq!(ceiling(&overridden), set);
    default.shutdown().await.unwrap();
    overridden.shutdown().await.unwrap();
}

/// D65: `--check` prints this host's persona as a did:key, and the
/// personas it accepts; the listening line carries it too.
#[cfg(feature = "seed-identity")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_host_names_its_persona_as_a_did_key() {
    use distillery::mesh_host::app;
    use distillery::mesh_host::settings::{HostSettings, to_hex};
    use insigne::document::did_key::did_key;
    use personae::IdentityProvider;

    let dir = tempfile::tempdir().unwrap();
    let seed_path = dir.path().join("identity.seed");
    std::fs::write(&seed_path, to_hex(&[P; 32])).unwrap();
    let other = did_key(&public(Q));
    let text = format!(
        "data_root = {root:?}\nbind = \"loopback\"\naccept_personas = [\"{other}\"]\n[identity]\nprofile = \"host\"\nsource = \"seed-file\"\npath = {seed:?}\n[discovery]\nmdns = false\n[resident]\nmaintenance_secs = 0\n",
        root = dir.path().join("data").display().to_string(),
        seed = seed_path.display().to_string(),
    );
    let file = dir.path().join("host.toml");
    std::fs::write(&file, text).unwrap();
    let settings = HostSettings::load(&file).unwrap();

    let own = did_key(
        &InMemoryProvider::from_seed([P; 32])
            .master_public_key()
            .to_bytes(),
    );
    assert!(own.starts_with("did:key:z6Mk"));
    let described = app::describe(&settings);
    assert!(
        described.contains(&format!("persona: {own}")),
        "{described}"
    );
    assert!(
        described.contains(&format!("  {own} (this host's own)")),
        "{described}"
    );
    assert!(described.contains(&format!("  {other}")), "{described}");

    let hosting = app::host(&settings).await.unwrap();
    let line = hosting.listening_line().await.unwrap();
    assert!(line.contains(&format!(" persona={own} ")), "{line}");
    hosting.resident.shutdown().await.unwrap();
}

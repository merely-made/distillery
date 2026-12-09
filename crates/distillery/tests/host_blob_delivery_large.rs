// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! P6, D57 and D62: a blob larger than 64 MiB, written to disk on one host,
//! reaches another through the courier. The second host finds the first by a
//! listed address, both start through `app::start` (the path the
//! `distillery-host` binary takes), neither holds the blob whole in memory,
//! and a fetch cut short resumes.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Duration;

use mesh::spec::{DeterminismClass, JobInput, JobSpec};
use mesh::{
    BlobRef, JobId, LeaseTerms, MESH_AUTHOR_SALT, MeshEvent, ResourceId,
};
use distillery::mesh_host::Step;
use insigne::document::did_key::did_key;
use personae::{IdentityProvider, InMemoryProvider};

use distillery::mesh_host::app;
use distillery::mesh_host::settings::{HostSettings, to_hex};
use distillery::mesh_host::{BlobCourier, DeliverySettings, TransportCourier};

const MESH: [u8; 32] = [0x5e; 32];
const BLOB_BYTES: u64 = 160 * 1024 * 1024;

fn settings(dir: &Path, seed: u8, peers: &str, extra: &str) -> HostSettings {
    let seed_path = dir.join("identity.seed");
    std::fs::write(&seed_path, to_hex(&[seed; 32])).unwrap();
    let text = format!(
        r#"
data_root = {root:?}
mesh_id = "{mesh}"
bind = "loopback"
accept_personas = [{accepted}]
[identity]
profile = "host-{seed}"
source = "seed-file"
path = {seed_path:?}
[discovery]
mdns = false
peers = [{peers}]
[resident]
tick_ms = 50
maintenance_secs = 0
blob_gc_secs = 3600
{extra}
"#,
        root = dir.join("data").display().to_string(),
        mesh = to_hex(&MESH),
        accepted = accepted(),
        seed_path = seed_path.display().to_string(),
    );
    let file = dir.join("host.toml");
    std::fs::write(&file, text).unwrap();
    HostSettings::load(&file).unwrap()
}

/// Both hosts' personas, so each admits the other to the named mesh (D57).
fn accepted() -> String {
    [0xa1, 0xb2]
        .map(|seed| {
            let master = InMemoryProvider::from_seed([seed; 32]).master_public_key();
            format!("{:?}", did_key(&master.to_bytes()))
        })
        .join(", ")
}

/// A file of `len` bytes that does not repeat, written a block at a time.
fn write_blob(path: &Path, len: u64) {
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let (mut state, mut block, mut left) = (0x9e37_79b9_7f4a_7c15u64, vec![0u8; 1 << 20], len);
    while left > 0 {
        for chunk in block.chunks_mut(8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            chunk.copy_from_slice(&state.to_le_bytes()[..chunk.len()]);
        }
        let n = left.min(block.len() as u64) as usize;
        file.write_all(&block[..n]).unwrap();
        left -= n as u64;
    }
    file.flush().unwrap();
}

fn window(path: &Path, offset: u64, len: usize) -> Vec<u8> {
    let mut file = std::fs::File::open(path).unwrap();
    file.seek(SeekFrom::Start(offset)).unwrap();
    let mut out = vec![0u8; len];
    file.read_exact(&mut out).unwrap();
    out
}

#[cfg(windows)]
fn peak_working_set() -> u64 {
    #[repr(C)]
    struct Counters {
        cb: u32,
        faults: u32,
        peak: usize,
        rest: [usize; 7],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(p: isize, c: *mut Counters, cb: u32) -> i32;
    }
    let mut c = Counters {
        cb: std::mem::size_of::<Counters>() as u32,
        faults: 0,
        peak: 0,
        rest: [0; 7],
    };
    // SAFETY: `c` is a correctly sized, writable PROCESS_MEMORY_COUNTERS.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.peak as u64
}

#[cfg(not(windows))]
fn peak_working_set() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        .map_or(0, |kb| kb * 1024)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_big_blob_on_disk_reaches_a_listed_peer_and_a_cut_fetch_resumes() {
    let (dir_a, dir_b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    run(dir_a.path(), dir_b.path()).await;
}

async fn run(dir_a: &Path, dir_b: &Path) {
    // Host A holds the blob. It lists nobody.
    let a = app::start(&settings(dir_a, 0xa1, "", "")).await.expect("host a");
    let key_a = a.authority().host().me();
    let port = a
        .transport()
        .carrier()
        .bound_sockets()
        .into_iter()
        .find(|s| s.is_ipv4())
        .expect("a v4 socket")
        .port();
    let listed = format!(
        r#"{{ key = "{}", addr = "127.0.0.1:{port}" }}"#,
        to_hex(&key_a)
    );
    // Host B finds A only by that listing.
    let b = app::start(&settings(dir_b, 0xb2, &listed, "")).await.expect("host b");

    let source = dir_a.join("model.bin");
    write_blob(&source, BLOB_BYTES);
    let before = peak_working_set();
    let blob = a
        .storage()
        .space()
        .put_path(&source)
        .await
        .expect("import by path");
    assert_eq!(blob.byte_len, BLOB_BYTES);
    assert!(a.storage().space().has(&blob).await);
    assert!(!b.storage().space().has(&blob).await, "b starts without it");

    // Windows of 100 ms, many retries: a fetch that restarted from nothing
    // each time could never finish a blob that takes longer than one window.
    let courier = TransportCourier::for_mesh(b.transport().carrier().clone(), b.storage().blobs(), MESH)
        .with_settings(DeliverySettings {
            timeout: Duration::from_millis(100),
            retries: 400,
            retry_wait: Duration::from_millis(5),
            cancel_poll: Duration::from_millis(50),
        });
    let started = std::time::Instant::now();
    let report = courier.fetch_reported(&blob, &[key_a]).await.expect("fetch");
    println!(
        "fetched {} MiB in {:?} over {} attempts; last error: {:?}",
        BLOB_BYTES >> 20,
        started.elapsed(),
        report.attempts,
        report.last_error
    );
    assert_eq!(report.served_by, Some(key_a), "served by the listed peer");
    assert!(
        report.attempts >= 2,
        "the 100 ms window must cut the fetch at least once: {report:?}"
    );
    assert!(courier.holds(&blob).await);

    // The bytes are the same ones, checked from disk windows.
    let copy = dir_b.join("copy.bin");
    b.storage().space().export_path(&blob, &copy).await.expect("export");
    assert_eq!(std::fs::metadata(&copy).unwrap().len(), BLOB_BYTES);
    for offset in [0, BLOB_BYTES / 3, BLOB_BYTES / 2 + 12345, BLOB_BYTES - 4096] {
        assert_eq!(window(&source, offset, 4096), window(&copy, offset, 4096));
    }
    let (range, total) = b.storage().space().read_range(&blob, 1 << 20, 4096).await.unwrap();
    assert_eq!((range, total), (window(&source, 1 << 20, 4096), BLOB_BYTES));

    let grown = peak_working_set().saturating_sub(before);
    println!(
        "peak working set grew {} MiB while moving {} MiB",
        grown >> 20,
        BLOB_BYTES >> 20
    );
    assert!(
        grown < BLOB_BYTES / 2,
        "memory grew {grown} bytes moving {BLOB_BYTES}"
    );

    b.shutdown().await.expect("b closes");
    a.shutdown().await.expect("a closes");
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn blake3_job(payload: BlobRef, extra: Vec<JobInput>) -> JobSpec {
    let mut spec = JobSpec::simple(
        ResourceId::parse("mesh.blake3/v1").unwrap(),
        "payload",
        payload,
        "result",
        32,
        DeterminismClass::Exact,
    )
    .leased(LeaseTerms::new(600_000, 60_000));
    spec.inputs.extend(extra);
    spec
}

async fn post(
    host: &distillery::ResidentAuthority<muniment::RedbBackend>,
    author: &personae::Ed25519Keypair,
    spec: JobSpec,
    nonce: u64,
) -> JobId {
    let event = MeshEvent::JobPostedV2 { spec: Box::new(spec), nonce, at_ms: now_ms() };
    let op = host.authority().host().synced().author(&mesh::MeshAuthor::in_process(author), &event).await.unwrap();
    JobId(*op.hash.as_bytes())
}

/// Tick both hosts until `done` holds over B's steps, within a bound.
async fn drive(
    a: &mut distillery::ResidentAuthority<muniment::RedbBackend>,
    b: &mut distillery::ResidentAuthority<muniment::RedbBackend>,
    seen: &mut Vec<Step>,
    mut done: impl FnMut(&[Step]) -> bool,
) {
    for _ in 0..600 {
        a.authority_mut().tick().await.expect("a ticks");
        seen.extend(b.authority_mut().tick().await.expect("b ticks"));
        if done(seen) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out; b saw {seen:#?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deliveries_land_in_the_step_stream_pieces_by_manifest_and_a_miss_is_recorded() {
    let (dir_a, dir_b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    // A lends nothing the job asks for, so B is the worker.
    let mut a = app::start(&settings(
        dir_a.path(),
        0xa1,
        "",
        "[device]\nallowed_resources = [\"mesh.echo/v1\"]",
    ))
    .await
    .expect("host a");
    let key_a = a.authority().host().me();
    let port = a
        .transport()
        .carrier()
        .bound_sockets()
        .into_iter()
        .find(|s| s.is_ipv4())
        .unwrap()
        .port();
    let listed = format!(r#"{{ key = "{}", addr = "127.0.0.1:{port}" }}"#, to_hex(&key_a));
    let courier = "[courier]\ntimeout_secs = 5\nretries = 1\nretry_wait_ms = 10\ncancel_poll_ms = 50";
    let mut b = app::start(&settings(dir_b.path(), 0xb2, &listed, courier))
        .await
        .expect("host b");
    let author = InMemoryProvider::from_seed([0xa1; 32])
        .derive_keypair(MESH_AUTHOR_SALT)
        .unwrap();
    let space = a.storage().space();

    // Forty pieces on A's disk, named by one manifest.
    let mut pieces = Vec::new();
    for i in 0..40u8 {
        let path = dir_a.path().join(format!("piece-{i}.bin"));
        write_blob(&path, 64 * 1024 + u64::from(i));
        pieces.push(space.put_path(&path).await.unwrap());
    }
    let manifest = space.put(&serde_json::to_vec(&pieces).unwrap()).await.unwrap();
    let payload = space.put(b"the job's own payload").await.unwrap();
    let input = JobInput { name: "pieces".into(), blob: manifest.clone() };
    let job = post(&a, &author, blake3_job(payload.clone(), vec![input]), 1).await;

    let mut seen = Vec::new();
    drive(&mut a, &mut b, &mut seen, |s| {
        s.iter().any(|x| matches!(x, Step::Completed { job: j, .. } if *j == job))
    })
    .await;
    let granted = seen.iter().position(|s| matches!(s, Step::Granted { job: j, .. } if *j == job)).unwrap();
    let delivered: Vec<_> = seen
        .iter()
        .enumerate()
        .filter_map(|(i, s)| match s {
            Step::Delivered { job: j, blob, from, .. } if *j == job => Some((i, blob.clone(), *from)),
            _ => None,
        })
        .collect();
    println!("b delivered {} inputs for the job", delivered.len());
    assert_eq!(delivered.len(), 2 + pieces.len(), "payload, manifest and every piece");
    assert!(delivered.iter().all(|(i, _, from)| *i > granted && *from == key_a));
    for piece in pieces.iter().chain([&manifest, &payload]) {
        assert!(b.storage().space().has(piece).await);
    }

    // A blob nobody holds: the miss is a record, then the lease is handed back.
    let ghost = BlobRef::blake3(b"nobody holds these bytes");
    let ghost_job = post(
        &a,
        &author,
        blake3_job(payload.clone(), vec![JobInput { name: "ghost".into(), blob: ghost.clone() }]),
        2,
    )
    .await;
    drive(&mut a, &mut b, &mut seen, |s| {
        s.iter().any(|x| matches!(x, Step::Completed { job: j, .. } if *j == ghost_job))
    })
    .await;
    let miss = seen
        .iter()
        .find_map(|s| match s {
            Step::DeliveryFailed { job: j, blob, attempts, reason, .. } if *j == ghost_job && *blob == ghost => {
                Some((*attempts, reason.clone()))
            },
            _ => None,
        })
        .expect("a delivery failure record");
    println!("miss recorded: attempts={} reason={}", miss.0, miss.1);
    assert_eq!(miss.0, 2, "one try and one retry against the one peer");
    assert!(seen.iter().any(|s| matches!(s, Step::InputHeld { job: j, .. } if *j == ghost_job)),
        "the payload B already held is recorded as held");
    // The blake3 resource never reads the ghost, so the job still completes: a
    // miss is a record, and only a run that needs the bytes fails on them.

    b.shutdown().await.expect("b closes");
    a.shutdown().await.expect("a closes");
}

/// mDNS needs a real network interface, so this runs on request:
/// `cargo test --test host_blob_delivery_large mdns -- --ignored`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn mdns_finds_a_peer_with_no_listing() {
    let (dir_a, dir_b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let on = |dir: &Path, seed| {
        let s = settings(dir, seed, "", "");
        HostSettings { bind: "wildcard".into(), discovery: distillery::mesh_host::settings::DiscoverySettings { mdns: true, peers: vec![], ..Default::default() }, ..s }
    };
    let a = app::start(&on(dir_a.path(), 0xa3)).await.expect("a");
    let b = app::start(&on(dir_b.path(), 0xb4)).await.expect("b");
    let key_a = a.authority().host().me();
    let blob = a.storage().space().put(b"found by mdns").await.unwrap();
    let courier = TransportCourier::for_mesh(b.transport().carrier().clone(), b.storage().blobs(), MESH)
        .with_settings(DeliverySettings {
            timeout: Duration::from_secs(3),
            retries: 10,
            retry_wait: Duration::from_millis(500),
            cancel_poll: Duration::from_millis(50),
        });
    let report = courier.fetch_reported(&blob, &[key_a]).await.unwrap();
    println!("mdns fetch: {report:?}");
    assert_eq!(report.served_by, Some(key_a));
    b.shutdown().await.unwrap();
    a.shutdown().await.unwrap();
}

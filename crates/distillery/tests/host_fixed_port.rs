// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A fixed listen port keeps a listed peer address valid across a restart
//! (D66/D72), and a port in use is a plain error naming it.

use std::path::Path;
use std::time::Duration;

use distillery::mesh_host::settings::{HostSettings, to_hex};
use distillery::mesh_host::{BlobCourier, DeliverySettings, TransportCourier, app};

const MESH: [u8; 32] = [0x5e; 32];

fn settings(dir: &Path, seed: u8, port: Option<u16>, peers: &str) -> HostSettings {
    let seed_path = dir.join("identity.seed");
    std::fs::write(&seed_path, to_hex(&[seed; 32])).unwrap();
    let port = port.map(|p| format!("port = {p}")).unwrap_or_default();
    let text = format!(
        r#"
data_root = {root:?}
mesh_id = "{mesh}"
bind = "loopback"
{port}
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
"#,
        root = dir.join("data").display().to_string(),
        mesh = to_hex(&MESH),
        seed_path = seed_path.display().to_string(),
    );
    let file = dir.join("host.toml");
    std::fs::write(&file, text).unwrap();
    HostSettings::load(&file).unwrap()
}

/// A port nothing holds right now: bind port 0, read it, drop the socket.
fn free_port() -> u16 {
    std::net::UdpSocket::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn v4_port<B>(host: &distillery::ResidentAuthority<B>) -> u16
where
    B: muniment::Backend + Clone + Send + Sync + 'static,
{
    host.transport()
        .carrier()
        .bound_sockets()
        .into_iter()
        .find(|s| s.is_ipv4())
        .expect("a v4 socket")
        .port()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fixed_port_survives_a_restart_and_a_listing_still_finds_the_host() {
    let (dir_a, dir_b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let port = free_port();
    let a_settings = settings(dir_a.path(), 0xa1, Some(port), "");

    let a = app::start(&a_settings).await.expect("host a, first start");
    assert_eq!(v4_port(&a), port);
    let key_a = a.authority().host().me();
    let blob = a.storage().space().put(b"held across a restart").await.unwrap();
    // A second host lists A's address, then A restarts under it.
    let listed = format!(r#"{{ key = "{}", addr = "127.0.0.1:{port}" }}"#, to_hex(&key_a));
    let b = app::start(&settings(dir_b.path(), 0xb2, None, &listed)).await.expect("host b");
    a.shutdown().await.expect("a closes");

    let a = app::start(&a_settings).await.expect("host a, second start");
    assert_eq!(v4_port(&a), port, "the same address after a restart");
    assert_eq!(a.authority().host().me(), key_a);
    assert!(a.storage().space().has(&blob).await);

    let courier = TransportCourier::for_mesh(b.transport().carrier().clone(), b.storage().blobs(), MESH)
        .with_settings(DeliverySettings {
            timeout: Duration::from_secs(3),
            retries: 20,
            retry_wait: Duration::from_millis(250),
            cancel_poll: Duration::from_millis(50),
        });
    let report = courier.fetch_reported(&blob, &[key_a]).await.expect("fetch after restart");
    assert_eq!(report.served_by, Some(key_a));
    assert!(courier.holds(&blob).await);

    b.shutdown().await.expect("b closes");
    a.shutdown().await.expect("a closes");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_port_in_use_is_an_error_naming_the_port() {
    let dir = tempfile::tempdir().unwrap();
    let held = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let port = held.local_addr().unwrap().port();
    let error = match app::start(&settings(dir.path(), 0xc3, Some(port), "")).await {
        Ok(_) => panic!("a bind on a held port must fail"),
        Err(error) => error.to_string(),
    };
    println!("{error}");
    assert!(error.contains(&port.to_string()), "{error}");
}

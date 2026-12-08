// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

use mesh::persona_fixtures::key;

use super::*;
use crate::inference_stage::listed_tests::{EXACT, MESH, Ring, STRANGER};
use crate::mesh_host::ManualClock;

fn settings() -> AutomaticStageSettings {
    AutomaticStageSettings {
        local_resident_bytes: 0,
        worker_layer_bytes: 0,
        max_peers: 2,
        max_hidden_bytes: 1024,
        discovery_timeout_ms: 100,
        discovery_every_ms: 10,
        lease_wait_ms: 1_000,
        call_timeout_ms: 1_000,
        poll_every_ms: 10,
        lease_duration_ms: 60_000,
        heartbeat_ms: 10_000,
    }
}

async fn planner(ring: &Ring, seed: u8) -> (Arc<StagePlanner>, Arc<IrohTransport>) {
    let network = Arc::new(IrohTransport::builder(&key(seed)).bind().await.unwrap());
    let planner = StagePlanner::new(
        network.clone(),
        MESH,
        ring.server.author.clone(),
        Arc::new(ManualClock::at(5_000)),
        EXACT,
        Arc::new(|_| true),
        settings(),
    )
    .unwrap();
    RemoteSessionProjection::refresh(&*planner, ring.board.clone());
    (planner, network)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_planner_dials_a_listed_peer_at_its_carrier_only_once_its_own_is_listed() {
    let ring = Ring::new();
    let client_carrier = PeerID::from_bytes(&ring.client.carrier).unwrap();
    let client_author = PeerID::from_bytes(&ring.client.author_key()).unwrap();

    // Positive control: on its listed carrier the planner plans with the
    // client, at the client's carrier key.
    let (listed, listed_network) = planner(&ring, ring.server_carrier_seed).await;
    assert_eq!(listed.uncarried(), None);
    assert!(listed.permits(client_carrier));
    assert_eq!(
        listed.permitted_carrier(&ring.client.author_key()),
        Some(client_carrier)
    );
    assert!(!listed.permits(client_author));

    // On a key its documents do not list, it plans with nobody and says why.
    let (unlisted, unlisted_network) = planner(&ring, STRANGER).await;
    let reason = unlisted.uncarried().unwrap();
    assert!(reason.contains("carrier"), "{reason}");
    assert!(!unlisted.permits(client_carrier));
    assert_eq!(unlisted.permitted_carrier(&ring.client.author_key()), None);

    listed_network.close().await.unwrap();
    unlisted_network.close().await.unwrap();
}

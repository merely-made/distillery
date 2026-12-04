// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The small Inkling model's layers in two stages on two endpoints in this
//! process, leased through the mesh and chained over protocol v2
//! (inkling-body D55's one-machine gate). The stages read the fixture
//! directory: the layer library does not hold Inkling rows yet.

use super::*;
use esp::infer::decoder::{Body, DecoderDevice, Sampler, TokenPicker, generate_ids_with};
use esp::infer::inkling::{Checkpoint, DraftPlacement, InklingConfig, InklingModel, InklingSettings};
use esp::infer::decoder::stage::LayerRange;

fn inkling_fixture() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../esp/tests/fixtures/inkling_tiny")
}

fn config() -> InklingConfig {
    InklingConfig::from_json_bytes(&std::fs::read(inkling_fixture().join("config.json")).unwrap()).unwrap()
}

fn inkling_settings(draft: DraftPlacement) -> InklingSettings {
    InklingSettings { expert_cache_bytes: 64 << 20, draft, ..InklingSettings::default() }
}

fn prompt() -> Vec<u32> {
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(inkling_fixture().join("reference.json")).unwrap()).unwrap();
    serde_json::from_value(reference["prompt"].clone()).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_endpoints_chain_inkling_stages_and_commit_the_whole_bodys_tokens() {
    const LOADER: &str = "burn-flex";
    const SESSION: &str = "inkling-tiny";
    let identities: Vec<_> = [151, 152, 153].into_iter().map(|s| InMemoryProvider::from_seed([s; 32])).collect();
    let keys: Vec<_> = identities.iter().map(|p| p.derive_keypair(MESH_AUTHOR_SALT).unwrap()).collect();
    let mut transports = Vec::new();
    for identity in &identities {
        transports.push(Arc::new(
            murm_sync::IrohOverlay::builder()
                .gossip()
                .mount(Arc::new(
                    IrohTransport::builder_for(&identity.derived_keypair(MESH_AUTHOR_SALT).unwrap())
                        .bind()
                        .await
                        .unwrap(),
                ))
                .await
                .unwrap(),
        ));
    }
    for (i, a) in transports.iter().enumerate() {
        for (j, b) in transports.iter().enumerate() {
            if i != j {
                a.add_peer(b.endpoint_addr().await.unwrap()).await.unwrap();
                a.set_topics(b.local_peer_id(), &[murm_sync::sync_overlay_topic(MESH)]).await.unwrap();
            }
        }
    }
    let mut synced = Vec::new();
    for transport in &transports {
        let (endpoint, gossip) = transport.sync_parts().unwrap();
        synced.push(SyncedMesh::join(endpoint, gossip, MeshStore::in_memory(), MESH).await.unwrap());
    }
    for i in 0..3 {
        let attestation = Box::new(identities[i].attest_derived_key(MESH_AUTHOR_SALT).unwrap());
        synced[i].author(&keys[i], &MeshEvent::DeviceAttested { attestation }).await.unwrap();
    }
    let settings = StageSettings {
        max_hidden_bytes: 16 << 20,
        call_timeout: Duration::from_secs(60),
        poll_every: Duration::from_millis(5),
        requires: mesh::ResourceRequirements { memory_mib: 1024, compute: mesh::ComputeClass::Cpu },
    };
    let clock = Arc::new(ManualClock::at(NOW));
    let mut services = Vec::new();
    for i in 1..3 {
        let factory = inkling_directory_stage_factory(
            inkling_fixture(),
            inkling_settings(DraftPlacement::Off),
            DecoderDevice::flex(),
            LOADER.into(),
            SESSION.into(),
            None,
        );
        let service = StageService::mount(
            transports[i].carrier().clone(),
            MESH,
            keys[i].public_key().to_bytes(),
            clock.clone(),
            LeasePolicy { max_skew_ms: 0 },
            settings.clone(),
            factory,
            Arc::new(|_| true),
        )
        .await
        .unwrap();
        services.push(service);
    }
    // One stage before the loop, the loop and the rest on the other.
    let ranges = [LayerRange { first: 0, end: 6 }, LayerRange { first: 6, end: 24 }];
    let row = ManifestId::of_blob(b"inkling-tiny fixture");
    let poster = synced.remove(0);
    let (mut hosts, mut jobs, mut requests) = (Vec::new(), Vec::new(), Vec::new());
    for (i, sync) in synced.into_iter().enumerate() {
        let request = StageRequest { row, session: SESSION.into(), loader: LOADER.into(), range: ranges[i] };
        let space = Arc::new(mesh::MemoryBlobSpace::in_memory());
        let input = space.put(&serde_json::to_vec(&request).unwrap()).await.unwrap();
        let spec = mesh::JobSpec::simple(
            stage_resource(services[i].server_peer()),
            "stage",
            input,
            "receipt",
            256,
            mesh::DeterminismClass::Observed,
        )
        .leased(LeaseTerms::new(600_000, 60_000));
        let event = MeshEvent::JobPostedV2 { spec: Box::new(spec), nonce: 40 + i as u64, at_ms: NOW };
        let post = poster.author(&keys[0], &event).await.unwrap();
        jobs.push(JobId(*post.hash.as_bytes()));
        let mut registry = ResourceRegistry::new();
        registry.register(services[i].resource()).unwrap();
        let mut config = HostConfig::supervised(space);
        config.registry = registry;
        config.clock = clock.clone();
        config.conditions = Arc::new(ObservedConditions::spare());
        config.policy = DevicePolicy::conservative();
        config.lease = LeasePolicy { max_skew_ms: 0 };
        config.facts = mesh::HostFacts { memory_mib: 2048, gpu: false };
        hosts.push(MeshHost::new(sync, keys[i + 1].clone(), config));
        requests.push(request);
    }
    let steps = Arc::new(Mutex::new(Vec::new()));
    let (stop, mut stopped) = tokio::sync::oneshot::channel();
    let (pump_services, pump_steps) = (services.clone(), steps.clone());
    let pump = tokio::spawn(async move {
        loop {
            for (host, service) in hosts.iter_mut().zip(&pump_services) {
                service.refresh(host.synced().board().await.unwrap());
                let tick = host.tick().await.unwrap();
                pump_steps.lock().unwrap().extend(tick);
                service.refresh(host.synced().board().await.unwrap());
            }
            tokio::select! { _ = &mut stopped => break, _ = tokio::time::sleep(Duration::from_millis(10)) => {} }
        }
        for host in hosts {
            host.shutdown().await.unwrap();
        }
    });
    let leases: Vec<LeaseId> = tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            let current = steps.lock().unwrap().clone();
            let leases: Vec<_> = jobs
                .iter()
                .filter_map(|job| {
                    current.iter().find_map(|step| match step {
                        Step::Granted { job: j, lease, .. } if j == job => Some(*lease),
                        _ => None,
                    })
                })
                .collect();
            if leases.len() == 2 && services.iter().enumerate().all(|(i, s)| s.is_active(jobs[i], leases[i])) {
                break leases;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("supervisors claim, grant and load both Inkling ranges");
    let peers: Vec<_> = (0..2)
        .map(|i| StagePeer {
            peer: transports[i + 1].local_peer_id(),
            credential: RemoteSessionClaim::signed(&keys[0], MESH, jobs[i], leases[i], 0, services[i].server_peer(), 0)
                .encode()
                .unwrap(),
            request: requests[i].clone(),
        })
        .collect();
    let (network, handle) = (transports[0].carrier().clone(), tokio::runtime::Handle::current());
    let result = tokio::task::spawn_blocking(move || {
        let text = config().text_config;
        let shape = StageShape { hidden: text.hidden_size, vocab: text.unpadded_vocab_size, context: text.model_max_length, layers: text.num_hidden_layers };
        let chain = Arc::new(
            StageChain::new(network, handle, peers, settings, WeightFormat::F32, shape, Arc::new(|_| true)).unwrap(),
        );
        chain.wait_ready().unwrap();
        let stages = InklingChain::new(chain.clone(), config()).unwrap();
        let checkpoint = Checkpoint::open(&inkling_fixture(), &config()).unwrap();
        let device = DecoderDevice::flex();
        // The head drafts on the coordinator; wrong drafts rewind the stages.
        let staged = InklingModel::load_staged(checkpoint, &inkling_settings(DraftPlacement::Cpu), &device, Box::new(stages)).unwrap();
        let counters = staged.counters();
        let whole = InklingModel::load(Checkpoint::open(&inkling_fixture(), &config()).unwrap(), &inkling_settings(DraftPlacement::Off), &device).unwrap();
        let mut runs = Vec::new();
        for seed in [None, Some(7u64)] {
            let picker = || match seed {
                None => TokenPicker::Greedy,
                Some(seed) => TokenPicker::Sampled(Sampler::new(0.85, Some(0.95), seed)),
            };
            let go = |body: &InklingModel| {
                generate_ids_with(body, &prompt(), 12, body.eos_token_ids(), &mut picker(), &mut |_| std::ops::ControlFlow::Continue(()))
            };
            let (reference, ours) = (go(&whole), go(&staged));
            assert_eq!(ours, reference, "seed {seed:?}");
            runs.push(ours);
        }
        assert!(counters.counts().drafts > 0, "the head drafted across the stages");
        let traffic = chain.traffic().lock().unwrap().clone();
        assert!(traffic.forwards > 0 && traffic.payload_bytes_sent > 0);
        chain.finish();
        (runs, traffic)
    })
    .await
    .unwrap();
    eprintln!("inkling stages over two endpoints: tokens {:?}, traffic {:?}", result.0, result.1);
    for service in &services {
        assert_eq!(service.last_refusal(), None, "every stage call, rewinds included, was served");
        service.shutdown().await.unwrap();
    }
    let _ = stop.send(());
    pump.await.unwrap();
    drop(poster);
    for transport in &transports {
        transport.close().await.unwrap();
    }
}

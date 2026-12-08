// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The small Inkling model's layers in two stages on two endpoints in this
//! process, leased through the mesh and chained over protocol v2
//! (inkling-body D55's one-machine gate). The stages read the fixture
//! directory, or layer libraries each holding one stage's pieces (D60); a
//! stage that cannot rewind restarts the run, which the chain records (D70).

use std::sync::atomic::AtomicBool;

use super::*;
use esp::infer::InferError;
use esp::infer::decoder::stage::{LayerRange, ServedStage, WireCall};
use esp::infer::decoder::{Body, DecoderDevice, Sampler, TokenPicker, generate_ids_with};
use esp::infer::inkling::library::{import_pieces, missing_pieces, stored_pieces};
use esp::infer::inkling::stage::InklingStage;
use esp::infer::inkling::{
    Checkpoint, DraftPlacement, InklingConfig, InklingModel, InklingSettings, stage_pieces,
};

const LOADER: &str = "burn-flex";
const SESSION: &str = "inkling-tiny";
/// One stage before the loop, the loop and the rest on the other.
const RANGES: [LayerRange; 2] = [
    LayerRange { first: 0, end: 6 },
    LayerRange { first: 6, end: 24 },
];

fn inkling_fixture() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../esp/tests/fixtures/inkling_tiny")
}

fn config() -> InklingConfig {
    InklingConfig::from_json_bytes(&std::fs::read(inkling_fixture().join("config.json")).unwrap())
        .unwrap()
}

fn inkling_settings(draft: DraftPlacement) -> InklingSettings {
    InklingSettings {
        expert_cache_bytes: 64 << 20,
        draft,
        ..InklingSettings::default()
    }
}

fn prompt() -> Vec<u32> {
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(inkling_fixture().join("reference.json")).unwrap())
            .unwrap();
    serde_json::from_value(reference["prompt"].clone()).unwrap()
}

fn directory_factory() -> Arc<StageFactory> {
    inkling_directory_stage_factory(
        inkling_fixture(),
        inkling_settings(DraftPlacement::Off),
        DecoderDevice::flex(),
        LOADER.into(),
        SESSION.into(),
        None,
    )
}

/// What a run over two stage services left behind.
struct Outcome {
    traffic: StageTraffic,
    refusals: Vec<Option<String>>,
}

/// Serve `RANGES` from `factories` on two endpoints, then generate greedy and
/// seeded through them, each run's tokens equal to the whole body's.
async fn two_endpoints(factories: Vec<Arc<StageFactory>>, row: ManifestId) -> Outcome {
    let identities: Vec<_> = [151, 152, 153]
        .into_iter()
        .map(|s| InMemoryProvider::from_seed([s; 32]))
        .collect();
    let keys: Vec<_> = identities
        .iter()
        .map(|p| p.derive_keypair(MESH_AUTHOR_SALT).unwrap())
        .collect();
    let mut transports = Vec::new();
    for identity in &identities {
        transports.push(Arc::new(
            murm_sync::IrohOverlay::builder()
                .gossip()
                .mount(Arc::new(
                    IrohTransport::builder_for(
                        &identity.derived_keypair(MESH_AUTHOR_SALT).unwrap(),
                    )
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
                a.set_topics(b.local_peer_id(), &[murm_sync::sync_overlay_topic(MESH)])
                    .await
                    .unwrap();
            }
        }
    }
    let mut synced = Vec::new();
    for transport in &transports {
        let (endpoint, gossip) = transport.space_parts().unwrap();
        synced.push(
            SyncedMesh::join(&endpoint, &gossip, MeshStore::in_memory(), MESH)
                .await
                .unwrap(),
        );
    }
    for i in 0..3 {
        let attestation = Box::new(identities[i].attest_derived_key(MESH_AUTHOR_SALT).unwrap());
        synced[i]
            .author(&mesh::MeshAuthor::in_process(&keys[i]), &MeshEvent::DeviceAttested { attestation })
            .await
            .unwrap();
    }
    let settings = StageSettings {
        max_hidden_bytes: 16 << 20,
        call_timeout: Duration::from_secs(60),
        poll_every: Duration::from_millis(5),
        requires: mesh::ResourceRequirements {
            memory_mib: 1024,
            compute: mesh::ComputeClass::Cpu,
        },
    };
    let clock = Arc::new(ManualClock::at(NOW));
    let mut services = Vec::new();
    for (i, factory) in (1..3).zip(factories) {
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
    let poster = synced.remove(0);
    let (mut hosts, mut jobs, mut requests) = (Vec::new(), Vec::new(), Vec::new());
    for (i, sync) in synced.into_iter().enumerate() {
        let request = StageRequest {
            row,
            session: SESSION.into(),
            loader: LOADER.into(),
            range: RANGES[i],
        };
        let space = Arc::new(mesh::MemoryBlobSpace::in_memory());
        let input = space
            .put(&serde_json::to_vec(&request).unwrap())
            .await
            .unwrap();
        let spec = mesh::JobSpec::simple(
            stage_resource(services[i].server_peer()),
            "stage",
            input,
            "receipt",
            256,
            mesh::DeterminismClass::Observed,
        )
        .leased(LeaseTerms::new(600_000, 60_000));
        let event = MeshEvent::JobPostedV2 {
            spec: Box::new(spec),
            nonce: 40 + i as u64,
            at_ms: NOW,
        };
        let post = poster.author(&mesh::MeshAuthor::in_process(&keys[0]), &event).await.unwrap();
        jobs.push(JobId(*post.hash.as_bytes()));
        let mut registry = ResourceRegistry::new();
        registry.register(services[i].resource()).unwrap();
        let mut config = HostConfig::supervised(space);
        config.registry = registry;
        config.clock = clock.clone();
        config.conditions = Arc::new(ObservedConditions::spare());
        config.policy = DevicePolicy::conservative();
        config.lease = LeasePolicy { max_skew_ms: 0 };
        config.facts = mesh::HostFacts {
            memory_mib: 2048,
            gpu: false,
        };
        hosts.push(MeshHost::new(sync, mesh::MeshAuthor::in_process(&keys[i + 1]), config));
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
            if leases.len() == 2
                && services
                    .iter()
                    .enumerate()
                    .all(|(i, s)| s.is_active(jobs[i], leases[i]))
            {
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
            credential: RemoteSessionClaim::signed(
                &mesh::MeshAuthor::in_process(&keys[0]),
                MESH,
                jobs[i],
                leases[i],
                0,
                services[i].server_peer(),
                0,
            )
            .unwrap()
            .encode()
            .unwrap(),
            request: requests[i].clone(),
        })
        .collect();
    let (network, handle) = (
        transports[0].carrier().clone(),
        tokio::runtime::Handle::current(),
    );
    let result = tokio::task::spawn_blocking(move || {
        let text = config().text_config;
        let shape = StageShape {
            hidden: text.hidden_size,
            vocab: text.unpadded_vocab_size,
            context: text.model_max_length,
            layers: text.num_hidden_layers,
        };
        let chain = Arc::new(
            StageChain::new(
                network,
                handle,
                peers,
                settings,
                WeightFormat::F32,
                shape,
                Arc::new(|_| true),
            )
            .unwrap(),
        );
        chain.wait_ready().unwrap();
        let stages = InklingChain::new(chain.clone(), config()).unwrap();
        let checkpoint = Checkpoint::open(&inkling_fixture(), &config()).unwrap();
        let device = DecoderDevice::flex();
        // The head drafts on the coordinator; wrong drafts rewind the stages.
        let staged = InklingModel::load_staged(
            checkpoint,
            &inkling_settings(DraftPlacement::Cpu),
            &device,
            Box::new(stages),
        )
        .unwrap();
        let counters = staged.counters();
        let whole = InklingModel::load(
            Checkpoint::open(&inkling_fixture(), &config()).unwrap(),
            &inkling_settings(DraftPlacement::Off),
            &device,
        )
        .unwrap();
        let mut runs = Vec::new();
        for seed in [None, Some(7u64)] {
            let picker = || match seed {
                None => TokenPicker::Greedy,
                Some(seed) => TokenPicker::Sampled(Sampler::new(0.85, Some(0.95), seed)),
            };
            let go = |body: &InklingModel| {
                generate_ids_with(
                    body,
                    &prompt(),
                    12,
                    body.eos_token_ids(),
                    &mut picker(),
                    &mut |_| std::ops::ControlFlow::Continue(()),
                )
            };
            let (reference, ours) = (go(&whole), go(&staged));
            assert_eq!(ours, reference, "seed {seed:?}");
            runs.push(ours);
        }
        assert!(
            counters.counts().drafts > 0,
            "the head drafted across the stages"
        );
        let traffic = chain.traffic().lock().unwrap().clone();
        assert!(traffic.forwards > 0 && traffic.payload_bytes_sent > 0);
        chain.finish();
        (runs, traffic)
    })
    .await
    .unwrap();
    eprintln!(
        "inkling stages over two endpoints: tokens {:?}, traffic {:?}",
        result.0, result.1
    );
    let mut refusals = Vec::new();
    for service in &services {
        refusals.push(service.last_refusal());
        service.shutdown().await.unwrap();
    }
    let _ = stop.send(());
    pump.await.unwrap();
    drop(poster);
    for transport in &transports {
        transport.close().await.unwrap();
    }
    Outcome {
        traffic: result.1,
        refusals,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_endpoints_chain_inkling_stages_and_commit_the_whole_bodys_tokens() {
    let row = ManifestId::of_blob(b"inkling-tiny fixture");
    let outcome = two_endpoints(vec![directory_factory(), directory_factory()], row).await;
    assert_eq!(
        outcome.refusals,
        [None, None],
        "every stage call, rewinds included, was served"
    );
    assert!(outcome.traffic.restarts.is_empty());
}

/// Copy one manifest and its bytes, as a courier delivers them.
async fn copy(from: &mut dyn eidetic::Store, to: &mut dyn eidetic::Store, id: ManifestId) {
    let manifest = eidetic::manifest::load_manifest(from, id)
        .await
        .unwrap()
        .unwrap();
    eidetic::manifest::save_manifest(to, &manifest)
        .await
        .unwrap();
    for source in &manifest.sources {
        if let eidetic::BlobSource::Local { key } = source {
            to.put(key, &from.get(key).await.unwrap().unwrap())
                .await
                .unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stages_load_from_libraries_holding_only_their_own_pieces() {
    let mut whole = eidetic::MemoryBackend::default();
    import_pieces(&mut whole, &inkling_fixture(), &config(), &mut |_, _| ())
        .await
        .unwrap();
    let (row, pieces) = stored_pieces(&mut whole).await.unwrap();
    let all: Vec<_> = pieces
        .all()
        .into_iter()
        .map(|(piece, artifact)| (piece, artifact.clone()))
        .collect();
    let mut factories = Vec::new();
    for range in RANGES {
        let needed = stage_pieces(&config(), range.first..range.end, false, false, |piece| {
            pieces.size(piece)
        })
        .unwrap();
        let mut part = eidetic::MemoryBackend::default();
        copy(&mut whole, &mut part, row).await;
        for (piece, _) in &needed.pieces {
            copy(&mut whole, &mut part, pieces.get(*piece).unwrap().blob).await;
        }
        // Every other piece is absent, so a read of one would fail the stage.
        let missing = missing_pieces(&mut part, &all).await.unwrap();
        assert_eq!(missing.len(), all.len() - needed.pieces.len(), "{range:?}");
        factories.push(inkling_library_stage_factory(
            Arc::new(tokio::sync::Mutex::new(part)),
            inkling_settings(DraftPlacement::Off),
            DecoderDevice::flex(),
            LOADER.into(),
            SESSION.into(),
            None,
        ));
    }
    let outcome = two_endpoints(factories, row).await;
    assert_eq!(
        outcome.refusals,
        [None, None],
        "both stages loaded and served from their pieces"
    );
    assert!(outcome.traffic.restarts.is_empty());
}

/// An Inkling stage whose first rewind fails.
struct FailFirstRewind {
    stage: InklingStage,
    failed: AtomicBool,
}

impl ServedStage for FailFirstRewind {
    fn forward_wire(
        &self,
        call: WireCall,
        bytes: &[u8],
        limit: usize,
    ) -> Result<Vec<u8>, InferError> {
        self.stage.forward_wire(call, bytes, limit)
    }
    fn rewind(&self, call: WireCall, to: usize) -> Result<(), InferError> {
        if !self.failed.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return Err(InferError::Backend("forced rewind failure".into()));
        }
        ServedStage::rewind(&self.stage, call, to)
    }
    fn drain(&self) -> Result<(), InferError> {
        self.stage.drain()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_stage_rewind_restarts_the_run_and_is_recorded() {
    let failing: Arc<StageFactory> = Arc::new(|request, _control| {
        let checkpoint =
            Checkpoint::open(&inkling_fixture(), &config()).map_err(|e| e.to_string())?;
        let settings = inkling_settings(DraftPlacement::Off);
        let stage =
            InklingStage::load(checkpoint, &settings, request.range, &DecoderDevice::flex())
                .map_err(|e| e.to_string())?;
        Ok(StageRuntime::cpu(FailFirstRewind {
            stage,
            failed: AtomicBool::new(false),
        }))
    });
    let row = ManifestId::of_blob(b"inkling-tiny fixture");
    // The tokens equal the whole body's (checked inside) despite the restart.
    let outcome = two_endpoints(vec![directory_factory(), failing], row).await;
    let restarts = &outcome.traffic.restarts;
    assert_eq!(restarts.len(), 1, "{restarts:?}");
    assert!(restarts[0].device.ends_with("layers 6..24"), "{restarts:?}");
    assert!(
        restarts[0]
            .reason
            .contains("restarted from the first token"),
        "{restarts:?}"
    );
    assert_eq!(outcome.refusals[0], None);
    assert!(
        outcome.refusals[1]
            .as_deref()
            .is_some_and(|r| r.contains("forced rewind failure")),
        "{:?}",
        outcome.refusals
    );
}

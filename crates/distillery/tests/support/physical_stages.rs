// Copyright 2026 Mark Alan Boykin
// SPDX-License-Identifier: MPL-2.0

use super::*;
use serde::{Deserialize, Serialize};
use std::io::{self, Write};
use std::path::PathBuf;

const LOADER: &str = "burn-wgpu";
const TOKENS: usize = 8;
const RECLAIM_AT: usize = 3;
const WIRE: &str = "ESP_STAGE ";
const LIMIT: Duration = Duration::from_secs(150);
type MemoryMesh = SyncedMesh<muniment::MemoryBackend>;

#[derive(Clone, Serialize, Deserialize)]
struct Peer {
    ticket: String,
    author: [u8; 32],
    root: [u8; 32],
}

#[derive(Serialize, Deserialize)]
struct Setup {
    coordinator: Peer,
    other_worker: Peer,
    mesh: [u8; 32],
    request: StageRequest,
    capacity: u64,
}

struct Seat {
    identity: InMemoryProvider,
    author: personae::Ed25519Keypair,
    network: Arc<P2pandaTransport>,
}

impl Seat {
    async fn open() -> Self {
        let mut seed = zeroize::Zeroizing::new([0; 32]);
        getrandom::fill(&mut *seed).unwrap();
        let identity = InMemoryProvider::from_seed(*seed);
        let author = identity.derive_keypair(MESH_AUTHOR_SALT).unwrap();
        let network =
            P2pandaTransport::builder_for(&identity.derived_keypair(MESH_AUTHOR_SALT).unwrap())
                .gossip()
                .bind()
                .await
                .unwrap();
        Self {
            identity,
            author,
            network: Arc::new(network),
        }
    }

    async fn peer(&self) -> Peer {
        Peer {
            ticket: self.network.ticket().await.unwrap(),
            author: self.author.public_key().to_bytes(),
            root: self.identity.master_keypair().public_key().to_bytes(),
        }
    }

    async fn join(&self, mesh: [u8; 32], peers: &[&Peer]) -> MemoryMesh {
        for peer in peers {
            let id = self.network.add_peer_ticket(&peer.ticket).await.unwrap();
            assert_eq!(id.to_bytes(), peer.author);
            self.network
                .set_topics(id, &[transport::sync_overlay_topic(mesh)])
                .await
                .unwrap();
        }
        let (endpoint, gossip) = self.network.sync_parts().unwrap();
        let sync = SyncedMesh::join(endpoint, gossip, MeshStore::in_memory(), mesh)
            .await
            .unwrap();
        sync.author(
            &self.author,
            &MeshEvent::DeviceAttested {
                attestation: Box::new(self.identity.attest_derived_key(MESH_AUTHOR_SALT).unwrap()),
            },
        )
        .await
        .unwrap();
        sync
    }
}

fn stage_settings() -> StageSettings {
    StageSettings {
        max_hidden_bytes: 16 << 20,
        call_timeout: Duration::from_secs(60),
        poll_every: Duration::from_millis(10),
        requires: mesh::ResourceRequirements {
            memory_mib: 1024,
            compute: mesh::ComputeClass::Gpu,
        },
    }
}

fn gpu_kind() -> esp::infer::decoder::DecoderGpuKind {
    use esp::infer::decoder::DecoderGpuKind;
    match std::env::var("ESP_STAGE_GPU").as_deref() {
        Ok("discrete") => DecoderGpuKind::DiscreteGpu(0),
        Ok("integrated") | Err(std::env::VarError::NotPresent) => DecoderGpuKind::IntegratedGpu(0),
        other => panic!("invalid ESP_STAGE_GPU: {other:?}"),
    }
}

fn gpu_device() -> DecoderDevice {
    DecoderDevice::wgpu(gpu_kind())
}

fn gpu_facts() -> esp::infer::decoder::GpuAdapterFacts {
    let facts = esp::infer::decoder::probe_gpu_adapter(gpu_kind()).unwrap();
    assert!(
        facts.matched_requested_class,
        "unexpected wgpu adapter: {facts}"
    );
    WeightFormat::F16.validate_device(&gpu_device()).unwrap();
    facts
}

fn send(value: impl Serialize) {
    let mut out = io::stdout().lock();
    writeln!(out, "{WIRE}{}", serde_json::to_string(&value).unwrap()).unwrap();
    out.flush().unwrap();
}

fn receive<T: serde::de::DeserializeOwned>() -> T {
    let mut line = String::new();
    assert!(
        io::stdin().read_line(&mut line).unwrap() > 0,
        "controller disconnected"
    );
    serde_json::from_str(&line).unwrap()
}

async fn receive_async<T: serde::de::DeserializeOwned + Send + 'static>() -> T {
    tokio::task::spawn_blocking(receive).await.unwrap()
}

async fn inputs(request: &StageRequest) -> (Arc<mesh::MemoryBlobSpace>, mesh::BlobRef) {
    let space = Arc::new(mesh::MemoryBlobSpace::in_memory());
    let input = space
        .put(&serde_json::to_vec(request).unwrap())
        .await
        .unwrap();
    (space, input)
}

struct Worker {
    host: MeshHost<muniment::MemoryBackend>,
    service: Arc<StageService>,
    conditions: Arc<ObservedConditions>,
}

impl Worker {
    async fn open(
        seat: &Seat,
        sync: MemoryMesh,
        library: Library,
        space: Arc<mesh::MemoryBlobSpace>,
        setup: &Setup,
    ) -> Self {
        let clock = Arc::new(ManualClock::at(NOW));
        let lease = LeasePolicy { max_skew_ms: 0 };
        let access = distillery::gpu::GpuAccess::default();
        let permitted_root = setup.coordinator.root;
        let worker_root = seat.identity.master_keypair().public_key().to_bytes();
        let service = StageService::mount(
            seat.network.clone(),
            setup.mesh,
            seat.author.public_key().to_bytes(),
            clock.clone(),
            lease,
            stage_settings(),
            library_stage_factory(
                library,
                gpu_device(),
                LOADER.into(),
                Some(access.clone()),
                setup.capacity,
            ),
            Arc::new(move |root| root == permitted_root || root == worker_root),
        )
        .await
        .unwrap();
        let mut registry = ResourceRegistry::new();
        registry.register(service.resource()).unwrap();
        let conditions = Arc::new(ObservedConditions::spare());
        let mut config = HostConfig::supervised(space);
        config.registry = registry;
        config.clock = clock;
        config.conditions = conditions.clone();
        config.policy = DevicePolicy::conservative();
        config.lease = lease;
        config.facts = mesh::HostFacts {
            memory_mib: 2048,
            gpu: true,
        };
        let mut host = MeshHost::new(sync, seat.author.clone(), config);
        host.set_gpu_access(access);
        Self {
            host,
            service,
            conditions,
        }
    }

    async fn tick(&mut self) -> Vec<Step> {
        self.service
            .refresh(self.host.synced().board().await.unwrap());
        let steps = self.host.tick().await.unwrap();
        self.service
            .refresh(self.host.synced().board().await.unwrap());
        steps
    }

    async fn active_lease(&mut self, job: JobId) -> LeaseId {
        let mut granted = None;
        let mut last_step = None;
        let result = tokio::time::timeout(LIMIT, async {
            loop {
                for step in self.tick().await {
                    if !matches!(step, Step::Idle) {
                        last_step = Some(step.clone());
                    }
                    if let Step::Granted {
                        job: found, lease, ..
                    } = step
                        && found == job
                    {
                        assert!(granted.replace(lease).is_none(), "duplicate stage grant");
                    }
                }
                if let Some(lease) = granted
                    && self.service.is_active(job, lease)
                {
                    return lease;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        match result {
            Ok(lease) => lease,
            Err(_) => {
                let board = self.host.synced().board().await.unwrap();
                panic!(
                    "stage lease did not activate: last step {last_step:?}; expected job on board: {}; jobs visible: {}; stage refusal: {:?}",
                    board.job(job).is_some(),
                    board.len(),
                    self.service.last_refusal()
                );
            },
        }
    }

    async fn reclaim(&mut self, job: JobId, lease: LeaseId) {
        self.conditions.in_use();
        tokio::time::timeout(LIMIT, async {
            let mut reclaimed = false;
            loop {
                reclaimed |= self.tick().await.iter().any(|step| {
                    matches!(step, Step::Reclaimed { job: j, lease: l, .. } if *j == job && *l == lease)
                });
                if reclaimed && self.service.private_drained() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("owner reclaim did not drain the exact stage lease");
    }

    async fn close(self) {
        self.service.shutdown().await.unwrap();
        self.host.shutdown().await.unwrap();
    }
}

async fn post(
    poster: &MemoryMesh,
    seat: &Seat,
    worker: &Peer,
    input: mesh::BlobRef,
    nonce: u64,
) -> JobId {
    let spec = mesh::JobSpec::simple(
        stage_resource(worker.author),
        "stage",
        input,
        "receipt",
        256,
        mesh::DeterminismClass::Observed,
    )
    .leased(LeaseTerms::new(600_000, 60_000));
    let op = poster
        .author(
            &seat.author,
            &MeshEvent::JobPostedV2 {
                spec: Box::new(spec),
                nonce,
                at_ms: NOW,
            },
        )
        .await
        .unwrap();
    JobId(*op.hash.as_bytes())
}

fn peak_rss_kib() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

async fn remote_worker(library: Library) {
    let gpu = gpu_facts();
    let seat = Seat::open().await;
    send(seat.peer().await);
    let setup: Setup = receive_async().await;
    let sync = seat
        .join(setup.mesh, &[&setup.coordinator, &setup.other_worker])
        .await;
    let (space, _) = inputs(&setup.request).await;
    let mut worker = Worker::open(&seat, sync, library, space, &setup).await;
    let job: JobId = receive_async().await;
    let lease = worker.active_lease(job).await;
    send(lease);

    let command = receive_async::<String>();
    tokio::pin!(command);
    loop {
        tokio::select! {
            message = &mut command => {
                assert_eq!(message, "reclaim");
                break;
            }
            _ = tokio::time::sleep(Duration::from_millis(10)) => {
                worker.tick().await;
            }
        }
    }
    worker.reclaim(job, lease).await;
    send(
        serde_json::json!({"reclaimed_job": job, "reclaimed_lease": lease, "private_drained": true}),
    );

    assert_eq!(receive_async::<String>().await, "finish");
    worker.close().await;
    seat.network.close().await.unwrap();
    send(serde_json::json!({"peak_rss_kib": peak_rss_kib(), "gpu": gpu}));
}

fn reference_provider(
    library: Library,
    resolved: &esp::infer::library::ResolvedInferenceRow,
    resident: bool,
) -> Box<dyn InferenceProvider> {
    let artifacts = resolved.layer_artifacts().unwrap();
    let source = move |index: usize, limit: usize| {
        let mut store = library.blocking_lock();
        pollster::block_on(artifacts[index].read(&mut *store, limit))
    };
    let source = Box::new(source);
    let device = gpu_device();
    let provider = if resident {
        resolved.load_resident_with_layer_source(&device, LOADER, TOKENS, source)
    } else {
        resolved.load_with_layer_source(&device, LOADER, TOKENS, Some(source))
    };
    Box::new(provider.unwrap())
}

async fn coordinator(library: Library, row: ManifestId, checkpoint: PathBuf) {
    let gpu = gpu_facts();
    let remote: Peer = receive_async().await;
    let seat = Seat::open().await;
    let local = Seat::open().await;
    let coordinator = seat.peer().await;
    let local_peer = local.peer().await;
    let mut mesh = [0; 32];
    getrandom::fill(&mut mesh).unwrap();
    let poster = seat.join(mesh, &[&local_peer, &remote]).await;
    let local_sync = local.join(mesh, &[&coordinator, &remote]).await;

    let resolved = resolve_library_session(&mut *library.lock().await, row)
        .await
        .unwrap();
    let resolved = Arc::new(resolved);
    assert_eq!(resolved.weight_format(), Some(WeightFormat::F16));
    let config = resolved.decoder_config().unwrap();
    let shape = StageShape {
        hidden: config.hidden_size,
        vocab: config.vocab_size,
        context: config.max_position_embeddings,
        layers: config.num_hidden_layers,
    };
    let session = resolved.session(LOADER).id().unwrap().to_string();
    let request = GenerationRequest {
        prompt: "What is the capital of France?".into(),
        max_tokens: TOKENS,
        temperature: 0.0,
        top_p: Some(0.9),
        seed: Some(19),
        ..Default::default()
    };
    // Finish the reference before creating leases so idle stages do not expire.
    let reference = {
        let library = library.clone();
        let resolved = resolved.clone();
        let request = request.clone();
        tokio::task::spawn_blocking(move || {
            let provider = reference_provider(library, &resolved, true);
            provider
                .generate_checkpointed(&request, None, &mut |_| Ok(()), &mut || false)
                .unwrap()
        })
        .await
        .unwrap()
    };
    assert!(reference.token_ids.len() > RECLAIM_AT);
    let costs = resolved.stage_layer_costs().unwrap();
    assert_eq!(costs.len(), 32, "expected the pinned 360M SmolLM2 row");
    let cut = costs.len() / 2;
    let capacity = costs[..cut]
        .iter()
        .sum::<u64>()
        .max(costs[cut..].iter().sum());
    let local_request = StageRequest {
        row,
        session,
        loader: LOADER.into(),
        range: esp::infer::decoder::stage::LayerRange { first: 0, end: cut },
    };
    let remote_request = StageRequest {
        range: esp::infer::decoder::stage::LayerRange {
            first: cut,
            end: costs.len(),
        },
        ..local_request.clone()
    };
    let local_setup = Setup {
        coordinator: seat.peer().await,
        other_worker: remote.clone(),
        mesh,
        request: local_request.clone(),
        capacity,
    };
    let (local_space, local_input) = inputs(&local_request).await;
    let mut worker = Worker::open(
        &local,
        local_sync,
        library.clone(),
        local_space,
        &local_setup,
    )
    .await;
    let (_, remote_input) = inputs(&remote_request).await;
    send(Setup {
        coordinator,
        other_worker: local_peer.clone(),
        mesh,
        request: remote_request.clone(),
        capacity,
    });
    let local_job = post(&poster, &seat, &local_peer, local_input, 0).await;
    let remote_job = post(&poster, &seat, &remote, remote_input, 1).await;
    send(remote_job);
    let local_lease = worker.active_lease(local_job).await;
    let remote_lease: LeaseId = receive_async().await;
    let (stop, mut stopped) = tokio::sync::oneshot::channel();
    let pump = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut stopped => break,
                _ = tokio::time::sleep(Duration::from_millis(10)) => { worker.tick().await; }
            }
        }
        worker.close().await;
    });

    let peers = [
        (local_peer, local_job, local_lease, local_request),
        (remote, remote_job, remote_lease, remote_request),
    ]
    .into_iter()
    .map(|(peer, job, lease, request)| StagePeer {
        peer: transport::PeerID::from_bytes(&peer.author).unwrap(),
        credential: RemoteSessionClaim::signed(&seat.author, mesh, job, lease, 0, peer.author, 0)
            .encode()
            .unwrap(),
        request,
    })
    .collect::<Vec<_>>();
    let network = seat.network.clone();
    let runtime = tokio::runtime::Handle::current();
    let summary = tokio::task::spawn_blocking(move || {
        let allowed = peers.iter().map(|stage| stage.peer).collect::<Vec<_>>();
        let chain = StageChain::new(
            network, runtime, peers.clone(), stage_settings(), WeightFormat::F16,
            shape,
            Arc::new(move |peer| allowed.contains(&peer)),
        )
        .unwrap();
        chain.wait_ready().unwrap();
        let traffic = chain.traffic();
        let staged = resolved.load_with_stages(&gpu_device(), LOADER, TOKENS, Box::new(chain)).unwrap();
        let start = std::time::Instant::now();
        let mut first_token_seconds = None;
        let normal = staged.generate_checkpointed(&request, None, &mut |cp| {
            if cp.token_ids.len() == 1 {
                first_token_seconds.get_or_insert_with(|| start.elapsed().as_secs_f64());
            }
            Ok(())
        }, &mut || false).unwrap();
        let normal_seconds = start.elapsed().as_secs_f64();
        let normal_traffic = traffic.lock().unwrap().clone();
        assert_eq!(normal.token_ids, reference.token_ids);
        assert_eq!(normal.draws, reference.draws);
        assert!(normal_traffic.payload_bytes_sent > 0);
        let fallback = StageFallbackProvider::new(
            Box::new(staged),
            Arc::new(move || Ok(reference_provider(library.clone(), &resolved, false))),
            "coordinator".into(),
        ).unwrap();

        let mut committed = None;
        let recovery = fallback.generate_checkpointed(&request, None, &mut |cp| {
            if cp.token_ids.len() == RECLAIM_AT && committed.is_none() {
                let bytes = serde_json::to_vec(cp).unwrap();
                let mut file = std::fs::File::create_new(&checkpoint).unwrap();
                file.write_all(&bytes).unwrap();
                file.sync_all().unwrap();
                committed = Some(cp.token_ids.clone());
                send("reclaim");
                let receipt: serde_json::Value = receive();
                assert_eq!(receipt["reclaimed_job"], serde_json::to_value(remote_job).unwrap());
                assert_eq!(receipt["reclaimed_lease"], serde_json::to_value(remote_lease).unwrap());
                assert_eq!(receipt["private_drained"], true);
            }
            Ok(())
        }, &mut || false).unwrap();
        assert_eq!(committed.as_deref(), Some(&reference.token_ids[..RECLAIM_AT]));
        assert!(recovery.complete);
        assert_eq!(recovery.token_ids, reference.token_ids);
        assert_eq!(recovery.draws, reference.draws);
        assert_eq!(recovery.placements.len(), 1);
        assert_eq!(recovery.placements[0].at_token, RECLAIM_AT);
        serde_json::json!({
            "row": row.to_string(), "backend": LOADER, "format": WeightFormat::F16,
            "ranges": peers.iter().map(|p| p.request.range).collect::<Vec<_>>(),
            "reference": reference.token_ids, "staged": normal.token_ids, "recovered": recovery.token_ids,
            "first_token_seconds": first_token_seconds.unwrap(), "staged_seconds": normal_seconds,
            "traffic": normal_traffic, "placements": recovery.placements,
            "coordinator_peak_rss_kib": peak_rss_kib(), "coordinator_gpu": gpu,
        })
    })
    .await;
    let _ = stop.send(());
    pump.await.unwrap();
    drop(poster);
    local.network.close().await.unwrap();
    seat.network.close().await.unwrap();
    send(summary.unwrap());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires a prepared f16 SmolLM2 library and two native GPU processes"]
async fn smollm2_physical_stages() {
    let path = PathBuf::from(std::env::var_os("ESP_STAGE_LIBRARY").expect("ESP_STAGE_LIBRARY"));
    assert!(
        path.is_file(),
        "missing prepared library {}",
        path.display()
    );
    let library = Arc::new(tokio::sync::Mutex::new(
        muniment::RedbBackend::open(&path).unwrap(),
    ));
    match std::env::var("ESP_STAGE_ROLE").as_deref() {
        Ok("worker") => remote_worker(library).await,
        Ok("coordinator") => {
            let row =
                ManifestId(eidetic::Hash::parse(&std::env::var("ESP_STAGE_ROW").unwrap()).unwrap());
            let checkpoint = PathBuf::from(std::env::var_os("ESP_STAGE_CHECKPOINT").unwrap());
            coordinator(library, row, checkpoint).await;
        },
        other => panic!("invalid ESP_STAGE_ROLE: {other:?}"),
    }
}

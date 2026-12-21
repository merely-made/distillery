use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use insigne::DerivedKeyAttestation;
use mesh::{
    DevicePolicy, HostFacts, HostOffer, JobId, LeaseId, LeaseProgress, MeshEvent, MeshSyncError,
    ReclaimReason, SyncedMesh, WorkerAction, next_action_with_availability, spec::CheckpointClass,
};
use muniment::Backend;

pub use crate::mesh_host::config::{BlobSpace, HostConfig};
use crate::mesh_host::courier::BlobCourier;
use crate::mesh_host::delivery::DeliveryLog;
use crate::mesh_host::earned::Held;
use crate::mesh_host::inflight::InFlight;
pub use crate::mesh_host::step::{HostError, Step};

pub struct MeshHost<B: Backend + Clone + Send + Sync + 'static> {
    pub(super) synced: SyncedMesh<B>,
    pub(super) signer: mesh::MeshAuthor,
    pub(super) me: [u8; 32],
    pub(super) config: HostConfig,
    pub(super) inflight: BTreeMap<JobId, InFlight>,
    pub(super) earned: VecDeque<Held>,
    pub(super) gpu: Option<crate::gpu::GpuAccess>,
    pub(super) admission: Option<Arc<dyn Fn(&mesh::Job, &mesh::JobBoard) -> bool + Send + Sync>>,
    pub(super) deliveries: DeliveryLog,
}

impl<B: Backend + Clone + Send + Sync + 'static> MeshHost<B> {
    pub fn register_resource(
        &mut self,
        resource: std::sync::Arc<dyn mesh::MeshResource>,
    ) -> Result<(), mesh::RegistryError> {
        let gpu = resource.descriptor().requires.compute == mesh::ComputeClass::Gpu;
        self.config.registry.register(resource)?;
        self.config.facts.gpu |= gpu;
        Ok(())
    }
    pub fn new(synced: SyncedMesh<B>, author: mesh::MeshAuthor, config: HostConfig) -> Self {
        Self {
            synced,
            me: author.public_key(),
            signer: author,
            config,
            inflight: BTreeMap::new(),
            earned: VecDeque::new(),
            gpu: None,
            admission: None,
            deliveries: DeliveryLog::default(),
        }
    }

    pub fn me(&self) -> [u8; 32] {
        self.me
    }

    #[cfg(feature = "inference-stages")]
    pub(crate) async fn post_inference_stage(
        &self,
        peer: [u8; 32],
        request: &crate::inference_stage::StageRequest,
        requires: mesh::ResourceRequirements,
        terms: mesh::LeaseTerms,
        nonce: u64,
    ) -> Result<JobId, String> {
        self.post_inference_stage_with_pieces(peer, request, requires, terms, nonce, &[])
            .await
    }

    #[cfg(feature = "inference-stages")]
    pub(crate) async fn post_inference_stage_with_pieces(
        &self,
        peer: [u8; 32],
        request: &crate::inference_stage::StageRequest,
        requires: mesh::ResourceRequirements,
        terms: mesh::LeaseTerms,
        nonce: u64,
        pieces: &[mesh::BlobRef],
    ) -> Result<JobId, String> {
        let bytes = serde_json::to_vec(request).map_err(|e| e.to_string())?;
        let input = self
            .config
            .blobs
            .as_sink()
            .commit(&bytes)
            .await
            .map_err(|e| e.to_string())?;
        let mut spec = mesh::JobSpec::simple(
            crate::inference_stage::stage_resource(peer),
            "stage",
            input.clone(),
            "receipt",
            256,
            mesh::DeterminismClass::Observed,
        )
        .leased(terms);
        spec.inputs.push(mesh::spec::JobInput {
            name: "reservation".into(),
            blob: input,
        });
        spec.requirements = requires;
        spec.inputs.extend(self.piece_inputs(pieces).await?);
        self.author(&MeshEvent::JobPostedV2 {
            spec: Box::new(spec),
            nonce,
            at_ms: self.config.clock.now_ms(),
        })
        .await
        .map(JobId)
        .map_err(|e| e.to_string())
    }



    pub fn synced(&self) -> &SyncedMesh<B> {
        &self.synced
    }

    pub fn running(&self) -> impl Iterator<Item = JobId> + '_ {
        self.inflight.keys().copied()
    }

    pub fn progress(&self, job: JobId) -> Option<LeaseProgress> {
        self.inflight.get(&job).map(|f| f.handle.progress())
    }

    pub fn policy(&self) -> &DevicePolicy {
        &self.config.policy
    }

    pub fn facts(&self) -> HostFacts {
        let mut facts = self.config.facts;
        if self
            .gpu
            .as_ref()
            .is_some_and(|gpu| gpu.foreground_requested())
        {
            facts.gpu = false;
        }
        facts
    }

    pub fn set_gpu_access(&mut self, gpu: crate::gpu::GpuAccess) {
        self.gpu = Some(gpu);
    }
    pub fn set_courier(&mut self, courier: Arc<dyn BlobCourier>) {
        self.config.courier = courier;
    }

    pub fn set_admission(
        &mut self,
        admission: Arc<dyn Fn(&mesh::Job, &mesh::JobBoard) -> bool + Send + Sync>,
    ) {
        self.admission = Some(admission);
    }

    pub fn set_policy(&mut self, policy: DevicePolicy) {
        self.config.policy = policy;
    }

    pub async fn checkpoint(&self) -> Result<mesh::RetentionCheckpoint, HostError> {
        let (_, checkpoint) = self
            .synced
            .checkpoint(&self.signer, self.config.clock.now_ms())
            .await?;
        Ok(checkpoint)
    }

    pub async fn checkpoint_if_advanced(
        &self,
    ) -> Result<Option<mesh::RetentionCheckpoint>, HostError> {
        let mesh_id = self.synced.mesh_id();
        let candidate = self
            .synced
            .store()
            .build_checkpoint(mesh_id, self.config.clock.now_ms())
            .await?;
        let current = self.synced.store().latest_checkpoint(mesh_id).await?;
        let advanced = match current {
            Some(current) => current.checkpoint.frontier != candidate.frontier,
            None => !candidate.frontier.is_empty(),
        };
        if !advanced {
            return Ok(None);
        }

        self.checkpoint().await.map(Some)
    }

    pub async fn shutdown(mut self) -> Result<(), HostError> {
        for flight in self.inflight.values() {
            flight.handle.cancel();
            flight.task.abort();
        }
        let inflight = std::mem::take(&mut self.inflight);
        for (_, flight) in inflight {
            let _ = flight.task.await;
        }
        if let Some(gpu) = &self.gpu {
            while gpu.is_occupied() {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        }
        self.synced.leave().await?;
        Ok(())
    }

    pub async fn announce(&self, attestation: DerivedKeyAttestation) -> Result<(), HostError> {
        self.author(&MeshEvent::DeviceAttested {
            attestation: Box::new(attestation),
        })
        .await?;
        Ok(())
    }

    pub async fn present(
        &self,
        persona_document: String,
        device_document: String,
    ) -> Result<(), HostError> {
        self.author(&MeshEvent::DevicePresented {
            persona_document,
            device_document,
        })
        .await?;
        Ok(())
    }

    pub async fn tick(&mut self) -> Result<Vec<Step>, HostError> {
        let mut steps = Vec::new();
        match self.tick_into(&mut steps).await {
            Ok(()) => Ok(steps),
            Err(HostError::Sync(MeshSyncError::Signing(refusal))) => {
                steps.push(Step::AuthoringRefused {
                    reason: refusal.to_string(),
                });
                Ok(steps)
            },
            Err(error) => Err(error),
        }
    }

    async fn tick_into(&mut self, steps: &mut Vec<Step>) -> Result<(), HostError> {
        let now_ms = self.config.clock.now_ms();
        if let Some(admit) = self.admission.clone() {
            let board = self.synced.board().await?;
            let rejected: Vec<_> = self
                .inflight
                .keys()
                .filter_map(|id| {
                    let job = board.job(*id)?;
                    (!admit(job, &board)).then_some((*id, job.spec.as_ref()?.checkpoint))
                })
                .collect();
            for (job, class) in rejected {
                self.begin_reclaim(job, ReclaimReason::PolicyChange, class, now_ms);
                steps.push(Step::AwaitingStop { job });
            }
        }
        if self
            .gpu
            .as_ref()
            .is_some_and(|gpu| gpu.foreground_requested())
        {
            let board = self.synced.board().await?;
            let jobs: Vec<_> = self
                .inflight
                .keys()
                .filter_map(|job| {
                    let spec = board.job(*job)?.spec.as_ref()?;
                    let resource = self.config.registry.get(&spec.resource)?;
                    (resource.descriptor().requires.compute == mesh::spec::ComputeClass::Gpu)
                        .then_some((*job, spec.checkpoint))
                })
                .collect();
            for (job, class) in jobs {
                self.begin_reclaim(job, ReclaimReason::ForegroundActivity, class, now_ms);
                steps.push(Step::AwaitingStop { job });
            }
        }
        steps.extend(self.delivery_steps());
        self.reap(now_ms, steps).await?;
        let board = self.synced.board().await?;
        steps.extend(self.abandon_lost_leases(&board, now_ms));
        self.escalate_reclaims(now_ms);

        let action = {
            let mut conditions = self.config.conditions.conditions();
            conditions.running_jobs = self.inflight.len() as u32;
            let running: Vec<JobId> = self.inflight.keys().copied().collect();
            let offer = HostOffer::new(&self.config.registry, self.facts(), &self.config.policy)
                .at(now_ms)
                .observing(conditions)
                .running(&running)
                .with_lease_policy(self.config.lease);
            let unavailable: Vec<JobId> = board
                .jobs()
                .filter(|job| {
                    if self
                        .admission
                        .as_ref()
                        .is_some_and(|admit| !admit(job, &board))
                    {
                        return true;
                    }
                    job.spec
                        .as_ref()
                        .and_then(|spec| self.config.registry.get(&spec.resource))
                        .is_some_and(|adapter| !adapter.available_for(job))
                })
                .map(|job| job.id)
                .collect();
            next_action_with_availability(&board, &self.me, &offer, &unavailable)
        };

        match action {
            WorkerAction::Idle => steps.push(Step::Idle),
            WorkerAction::Claim(job) => {
                self.author(&MeshEvent::JobClaimed {
                    job: job.0,
                    at_ms: now_ms,
                })
                .await?;
                steps.push(Step::Claimed { job });
            },
            WorkerAction::Grant {
                job,
                epoch,
                granted_at_ms,
                expires_at_ms,
            } => {
                let op = self
                    .author(&MeshEvent::LeaseGranted {
                        job: job.0,
                        epoch,
                        granted_at_ms,
                        expires_at_ms,
                    })
                    .await?;
                steps.push(Step::Granted {
                    job,
                    epoch,
                    lease: LeaseId(op),
                });
            },
            WorkerAction::Heartbeat { job, lease } => {
                let progress = self
                    .inflight
                    .get(&job)
                    .map(|f| f.handle.progress())
                    .unwrap_or_default();
                self.author(&MeshEvent::LeaseHeartbeat {
                    job: job.0,
                    lease: lease.0,
                    progress,
                    at_ms: now_ms,
                })
                .await?;
                steps.push(Step::Heartbeat {
                    job,
                    lease,
                    progress,
                });
            },
            WorkerAction::Execute(job) => {
                if let Some(step) = self.start(&board, job, now_ms) {
                    steps.push(step);
                }
            },
            WorkerAction::Reclaim { job, lease, reason } => {
                let class = board
                    .job(job)
                    .and_then(|j| j.spec.as_ref())
                    .map_or(CheckpointClass::Restart, |spec| spec.checkpoint);
                self.begin_reclaim(job, reason, class, now_ms);
                steps.push(Step::AwaitingStop { job });
                let _ = lease;
            },
        }
        Ok(())
    }








}

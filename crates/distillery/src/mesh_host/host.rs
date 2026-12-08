// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The supervisor: one tick, and everything it is allowed to do.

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

/// The host supervisor.
///
/// Owns the in-flight job map and their control handles, the registry, blob
/// access, and the OS-facing seams. Drives [`mesh::next_action`] on a tick that never
/// blocks on execution, which is what makes heartbeats and owner reclaim
/// possible at all.
pub struct MeshHost<B: Backend + Clone + Send + Sync + 'static> {
    pub(super) synced: SyncedMesh<B>,
    /// The mesh author this host signs as.
    pub(super) signer: mesh::MeshAuthor,
    pub(super) me: [u8; 32],
    pub(super) config: HostConfig,
    pub(super) inflight: BTreeMap<JobId, InFlight>,
    /// What stopped runs earned and the author has not signed yet (D61).
    pub(super) earned: VecDeque<Held>,
    pub(super) gpu: Option<crate::gpu::GpuAccess>,
    pub(super) admission: Option<Arc<dyn Fn(&mesh::Job, &mesh::JobBoard) -> bool + Send + Sync>>,
    pub(super) deliveries: DeliveryLog,
}

impl<B: Backend + Clone + Send + Sync + 'static> MeshHost<B> {
    /// Register an owner-composed resource between supervisor ticks. Existing
    /// runs retain their adapters; host facts and lending policy still govern
    /// whether the new offer may claim work.
    pub fn register_resource(
        &mut self,
        resource: std::sync::Arc<dyn mesh::MeshResource>,
    ) -> Result<(), mesh::RegistryError> {
        let gpu = resource.descriptor().requires.compute == mesh::ComputeClass::Gpu;
        self.config.registry.register(resource)?;
        self.config.facts.gpu |= gpu;
        Ok(())
    }
    /// A host that signs as `author`, wherever its key is held.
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

    /// Owner stage posts are drained on the supervisor's single authoring
    /// path. Actor threads never race the mesh author's log sequence.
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

    /// As [`post_inference_stage`](Self::post_inference_stage), naming the
    /// weight pieces the worker must hold before it loads the stage. They
    /// ride as job inputs the worker's courier fetches after the grant; more
    /// than a few go in one manifest input (see [`PIECES_INPUT`]).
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

    /// Jobs running on this device right now.
    pub fn running(&self) -> impl Iterator<Item = JobId> + '_ {
        self.inflight.keys().copied()
    }

    /// What a running job last reported.
    pub fn progress(&self, job: JobId) -> Option<LeaseProgress> {
        self.inflight.get(&job).map(|f| f.handle.progress())
    }

    pub fn policy(&self) -> &DevicePolicy {
        &self.config.policy
    }

    /// The composed device offer, with the GPU withdrawn while foreground
    /// inference waits for or holds it.
    ///
    /// Exposed for the same reason [`policy`](Self::policy) is: a composition
    /// that claims it reached the supervisor is making a claim somebody has to
    /// be able to check. `HostFacts` decides which jobs this device will admit
    /// at all, so a receipt that asserts on the composed facts is asserting on
    /// the offer the ring actually sees.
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

    /// Compose the same ownership gate into the GPU resource and foreground
    /// lane. CPU resources retain their normal admission and reclaim policy.
    pub fn set_gpu_access(&mut self, gpu: crate::gpu::GpuAccess) {
        self.gpu = Some(gpu);
    }
    /// Attach delivery for owner-composed multi-device resources.
    pub fn set_courier(&mut self, courier: Arc<dyn BlobCourier>) {
        self.config.courier = courier;
    }

    /// A product's live author boundary. Decisions are sampled outside the pure
    /// worker; withdrawing admission reclaims existing work at the next tick.
    pub fn set_admission(
        &mut self,
        admission: Arc<dyn Fn(&mesh::Job, &mesh::JobBoard) -> bool + Send + Sync>,
    ) {
        self.admission = Some(admission);
    }

    /// Replace the owner's settings. The new policy governs the very next tick:
    /// it changes what this device will *offer* immediately, and — because the
    /// same settings decide whether running work must stop — can reclaim a job
    /// already in flight.
    pub fn set_policy(&mut self, policy: DevicePolicy) {
        self.config.policy = policy;
    }

    /// Author an owner-governed retention checkpoint at this host's current
    /// clock reading.
    ///
    /// This is explicit rather than part of [`tick`](Self::tick): retention is
    /// an owner setting and may be refused while a live lease needs the event
    /// prefix. A product host such as Distillery decides when maintenance runs.
    pub async fn checkpoint(&self) -> Result<mesh::RetentionCheckpoint, HostError> {
        let (_, checkpoint) = self
            .synced
            .checkpoint(&self.signer, self.config.clock.now_ms())
            .await?;
        Ok(checkpoint)
    }

    /// Author a retention checkpoint only when the event frontier has moved.
    ///
    /// A resident product may ask for maintenance on a cadence. Re-authoring
    /// the same frontier on every interval would grow the checkpoint log while
    /// proving nothing new, so this compares the candidate with the latest
    /// accepted checkpoint first. An empty mesh also stays empty until it has
    /// an event worth checkpointing.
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

    /// Stop every local run and leave the sync lane without detaching tasks.
    ///
    /// Process shutdown does not author a revoke or completion: there may be no
    /// transport left to carry it. The next host folds the still-live lease and
    /// its bounded window normally. What this boundary guarantees locally is
    /// that no job or sync task keeps device or store resources after it
    /// returns.
    pub async fn shutdown(mut self) -> Result<(), HostError> {
        for flight in self.inflight.values() {
            flight.handle.cancel();
            flight.task.abort();
        }
        let inflight = std::mem::take(&mut self.inflight);
        for (_, flight) in inflight {
            let _ = flight.task.await;
        }
        // Aborting an async job cannot abort its spawn_blocking worker. A
        // cancelled GPU trainer releases this guard only after its tensors
        // drop and the device synchronizes. Include lost-lease workers too.
        if let Some(gpu) = &self.gpu {
            while gpu.is_occupied() {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        }
        self.synced.leave().await?;
        Ok(())
    }

    /// Tell the ring which persona master key authorized this device's mesh
    /// authoring key, so peers can turn its jobs into a transport address.
    ///
    /// The attestation must be minted by the identity provider that owns the
    /// master — the supervisor holds only the derived key, and deliberately
    /// cannot forge one. Mint it with
    /// `provider.attest_derived_key(mesh::MESH_AUTHOR_SALT)`.
    pub async fn announce(&self, attestation: DerivedKeyAttestation) -> Result<(), HostError> {
        self.author(&MeshEvent::DeviceAttested {
            attestation: Box::new(attestation),
        })
        .await?;
        Ok(())
    }

    /// Present this device's signed persona and device documents, as
    /// [`announce`](Self::announce) presents an attestation: the board then
    /// resolves this author to its persona (persona document D53).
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

    /// One pass: reap finished runs, escalate any overdue reclaim, then take at
    /// most one new action. Never awaits a job's execution.
    ///
    /// When the author's signer refuses (custody locked, D60), nothing is
    /// stored or published: the pass ends with [`Step::AuthoringRefused`]
    /// and the host goes on; it authors again once the signer signs.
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
            // The supervisor owns this number; a source that guessed it could
            // talk the device past its own concurrency limit.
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
                // The payload comes from the run itself, so a heartbeat cannot
                // claim progress that did not happen.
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

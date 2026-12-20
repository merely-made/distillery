use mesh::{
    JobControl, JobId, LeaseId, MeshEvent, ReclaimReason, ReleaseReason, RunContext,
    registry::{run_job_for, run_legacy},
    spec::CheckpointClass,
};
use muniment::Backend;
use std::collections::BTreeSet;

use crate::mesh_host::carrier::carrier_of;
use crate::mesh_host::deliver::deliver_inputs;
use crate::mesh_host::delivery::DeliveryOutcome;
use crate::mesh_host::earned::{Earned, Held};
use crate::mesh_host::host::MeshHost;
use crate::mesh_host::inflight::{InFlight, Reclaiming, RunOutcome, release_reason, still_held};
use crate::mesh_host::step::{HostError, Step};

impl<B: Backend + Clone + Send + Sync + 'static> MeshHost<B> {
    #[cfg(feature = "inference-stages")]
    pub(super) async fn piece_inputs(
        &self,
        pieces: &[mesh::BlobRef],
    ) -> Result<Vec<mesh::spec::JobInput>, String> {
        const DIRECT: usize = 16;
        let input = |name: String, blob| mesh::spec::JobInput { name, blob };
        if pieces.len() <= DIRECT {
            return Ok(pieces
                .iter()
                .enumerate()
                .map(|(i, blob)| input(format!("piece-{i}"), blob.clone()))
                .collect());
        }
        let manifest = serde_json::to_vec(pieces).map_err(|e| e.to_string())?;
        let blob = self
            .config
            .blobs
            .as_sink()
            .commit(&manifest)
            .await
            .map_err(|e| e.to_string())?;
        Ok(vec![input(crate::mesh_host::deliver::PIECES_INPUT.into(), blob)])
    }

    pub(super) fn delivery_steps(&self) -> Vec<Step> {
        self.deliveries
            .drain()
            .into_iter()
            .map(|d| {
                let (job, blob, elapsed_ms) = (d.job, d.blob, d.elapsed_ms);
                match d.outcome {
                    DeliveryOutcome::Held => Step::InputHeld { job, blob },
                    DeliveryOutcome::Delivered { from, attempts } => Step::Delivered {
                        job,
                        blob,
                        from,
                        attempts,
                        elapsed_ms,
                    },
                    DeliveryOutcome::Failed { attempts, reason } => Step::DeliveryFailed {
                        job,
                        blob,
                        attempts,
                        reason: reason.unwrap_or_else(|| "nobody served it".into()),
                        elapsed_ms,
                    },
                    DeliveryOutcome::Cancelled { .. } => Step::DeliveryStopped { job, blob },
                }
            })
            .collect()
    }

    pub(super) fn abandon_lost_leases(&mut self, board: &mesh::JobBoard, now_ms: u64) -> Vec<Step> {
        let lost: Vec<(JobId, LeaseId)> = self
            .inflight
            .iter()
            .filter_map(|(job, flight)| {
                let held = flight.lease?;
                let ours = still_held(board, *job, held, &self.me, now_ms, &self.config.lease);
                (!ours).then_some((*job, held))
            })
            .collect();

        lost.into_iter()
            .map(|(job, lease)| {
                if let Some(flight) = self.inflight.remove(&job) {
                    flight.handle.cancel();
                }
                Step::LeaseLost { job, lease }
            })
            .collect()
    }

    pub(super) fn blob_sources(&self, board: &mesh::JobBoard, posted_by: [u8; 32]) -> Vec<[u8; 32]> {
        let directory = board.devices();
        let others: BTreeSet<[u8; 32]> = directory
            .entries()
            .map(|(author, _)| *author)
            .chain(directory.listed_entries().map(|(author, _)| author))
            .filter(|author| *author != posted_by)
            .collect();
        Some(posted_by)
            .into_iter()
            .chain(others)
            .filter(|author| *author != self.me)
            .filter_map(|author| carrier_of(directory, &author))
            .map(|carrier| carrier.to_bytes())
            .collect()
    }

    pub(super) fn start(&mut self, board: &mesh::JobBoard, job: JobId, now_ms: u64) -> Option<Step> {
        let record = board.job(job)?;
        let lease = match record.lease_at(now_ms, &self.config.lease) {
            mesh::LeasePhase::Held { lease, holder, .. } if holder == self.me => Some(lease),
            _ if record.lease_terms().is_some() => return None,
            _ => None,
        };
        let registry = self.config.registry.clone();
        let blobs = self.config.blobs.clone();
        let courier = self.config.courier.clone();
        let deliveries = self.deliveries.clone();
        let cancel_poll = self.config.delivery.cancel_poll;
        let (handle, control) = JobControl::new();

        let task = match (&record.spec, record.kind) {
            (Some(spec), _) => {
                let spec = spec.as_ref().clone();
                let from = self.blob_sources(board, record.posted_by);
                tokio::spawn(async move {
                    deliver_inputs(
                        job,
                        &spec,
                        &*blobs,
                        &*courier,
                        &from,
                        &control,
                        &deliveries,
                        cancel_poll,
                    )
                    .await;
                    run_job_for(
                        &registry,
                        RunContext { job, lease },
                        &spec,
                        blobs.as_source(),
                        blobs.as_sink(),
                        &control,
                    )
                    .await
                    .map(|output| RunOutcome::Committed(Box::new(output)))
                })
            },
            (None, Some(kind)) => {
                let payload = record.payload.clone()?;
                tokio::spawn(async move {
                    run_legacy(&registry, kind, &payload, &control)
                        .await
                        .map(RunOutcome::Inline)
                })
            },
            (None, None) => return None,
        };

        self.inflight.insert(
            job,
            InFlight {
                handle,
                task,
                lease,
                reclaim: None,
            },
        );
        Some(Step::Started { job, lease })
    }

    pub(super) fn begin_reclaim(
        &mut self,
        job: JobId,
        reason: ReclaimReason,
        class: CheckpointClass,
        now_ms: u64,
    ) {
        let grace = self.config.policy.reclaim_grace_ms;
        let Some(flight) = self.inflight.get_mut(&job) else {
            return;
        };
        if flight.is_reclaiming() {
            return;
        }
        let signalled = match class {
            CheckpointClass::Restart => {
                flight.handle.cancel();
                true
            },
            CheckpointClass::Resumable => {
                flight.handle.request_checkpoint();
                true
            },
            CheckpointClass::NonInterruptible => false,
        };
        flight.reclaim = Some(Reclaiming {
            reason,
            hard_cancel_at_ms: now_ms.saturating_add(if signalled { 0 } else { grace }),
            signalled,
        });
    }

    pub(super) fn escalate_reclaims(&mut self, now_ms: u64) {
        for flight in self.inflight.values_mut() {
            if let Some(reclaim) = flight.reclaim.as_mut()
                && !reclaim.signalled
                && now_ms >= reclaim.hard_cancel_at_ms
            {
                flight.handle.cancel();
                reclaim.signalled = true;
            }
        }
    }

    pub(super) async fn reap(&mut self, now_ms: u64, steps: &mut Vec<Step>) -> Result<(), HostError> {
        let finished: Vec<JobId> = self
            .inflight
            .iter()
            .filter(|(_, flight)| flight.task.is_finished())
            .map(|(job, _)| *job)
            .collect();

        for job in finished {
            let flight = self.inflight.remove(&job).expect("just listed");
            let stopped_at = flight.handle.progress();
            let outcome = flight.task.await;
            let lease = flight.lease;

            let succeeded = matches!(outcome, Ok(Ok(_)));
            let earned = match (flight.reclaim, lease, succeeded, outcome) {
                (Some(reclaim), Some(lease), false, _) => Earned::Revoked {
                    lease,
                    reason: reclaim.reason,
                    stopped_at,
                },
                (.., Ok(Ok(RunOutcome::Committed(output)))) => Earned::Committed { lease, output },
                (.., Ok(Ok(RunOutcome::Inline(result)))) => Earned::Inline(result),
                (.., Ok(Err(error))) => Earned::GivenBack {
                    lease,
                    reason: release_reason(&error),
                },
                (.., Err(_)) => Earned::GivenBack {
                    lease,
                    reason: ReleaseReason::Failed,
                },
            };
            self.earned.push_back(Held {
                job,
                earned,
                kept: false,
            });
        }
        self.author_earned(now_ms, steps).await
    }

    pub(super) async fn give_back(
        &mut self,
        job: JobId,
        lease: Option<LeaseId>,
        reason: ReleaseReason,
        now_ms: u64,
    ) -> Result<Step, HostError> {
        let Some(lease) = lease else {
            return Ok(Step::Released {
                job,
                lease: LeaseId([0; 32]),
                reason,
            });
        };
        self.author(&MeshEvent::LeaseReleased {
            job: job.0,
            lease: lease.0,
            reason,
            at_ms: now_ms,
        })
        .await?;
        Ok(Step::Released { job, lease, reason })
    }

    pub(super) async fn author(&self, event: &MeshEvent) -> Result<[u8; 32], HostError> {
        let op = self.synced.author(&self.signer, event).await?;
        Ok(*op.hash.as_bytes())
    }
}

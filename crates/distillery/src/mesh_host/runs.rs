// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Running jobs off the decision loop: start, reclaim, reap and hand back.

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
use crate::mesh_host::host::MeshHost;
use crate::mesh_host::inflight::{InFlight, Reclaiming, RunOutcome, release_reason, still_held};
use crate::mesh_host::step::{HostError, Step};

impl<B: Backend + Clone + Send + Sync + 'static> MeshHost<B> {
    /// Inputs naming `pieces`: one each up to the job's limit with room to
    /// spare, otherwise a single committed manifest.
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

    /// Take the deliveries finished since the last tick, as steps.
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

    /// Stop running anything this device no longer holds the lease for.
    ///
    /// A device can grant itself a lease on a board that has not caught up, win
    /// locally, and start work — and then lose to a peer's earlier grant once
    /// the facts arrive. That is the protocol working (the fold picks one
    /// winner), but the loser must notice: its run is wasted work, and a
    /// completion under a lease that never survived would be silently dropped
    /// by every peer. The same check covers an expired lease and a revoke
    /// authored elsewhere.
    ///
    /// Nothing is authored — a lease this device does not hold is not its to
    /// release. The cancelled task detaches and exits at its next cooperative
    /// point.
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

    /// Who to ask for a job's inputs, best first.
    ///
    /// The poster is the obvious holder — it named the bytes, so it had them.
    /// Every other known device, attested or listed, follows in author order,
    /// because a peer that already fetched the blob is just as good a source
    /// and the directory knows who they are. This device is never in the
    /// list: it has already looked locally.
    ///
    /// Sources are carrier keys: an attested author's own key, a listed
    /// author's carrier key ([`carrier_of`]). An author the board knows no
    /// carrier for is left out.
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

    /// Spawn a run off the decision loop.
    pub(super) fn start(&mut self, board: &mesh::JobBoard, job: JobId, now_ms: u64) -> Option<Step> {
        let record = board.job(job)?;
        // Bind the run to a lease only while this device actually holds it. A
        // phase can carry a lease id that belongs to somebody else (reclaimed,
        // lapsed, done), and tagging a run with one of those would author a
        // completion no peer would accept.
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
                    // Grant first, then fetch under the lease: pulling before
                    // the grant spends bandwidth on races this device may lose.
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

    /// Record the owner's demand and signal the run, according to what the job
    /// promised about interruption. Owner reclaim wins regardless of class; the
    /// class only decides how abrupt the handoff is.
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
                // Stop at a boundary the run can name, rather than throwing the
                // work away outright.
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

    /// A job that promised not to be interrupted still loses the device when
    /// its grace window runs out.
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

    /// Collect runs that have stopped and author what each one earned.
    pub(super) async fn reap(&mut self, now_ms: u64) -> Result<Vec<Step>, HostError> {
        let finished: Vec<JobId> = self
            .inflight
            .iter()
            .filter(|(_, flight)| flight.task.is_finished())
            .map(|(job, _)| *job)
            .collect();

        let mut steps = Vec::new();
        for job in finished {
            let flight = self.inflight.remove(&job).expect("just listed");
            let stopped_at = flight.handle.progress();
            let outcome = flight.task.await;
            let lease = flight.lease;

            // A run that finished before the cancel landed has nothing left to
            // stop, and its result is worth more than the revoke would be.
            let succeeded = matches!(outcome, Ok(Ok(_)));
            if let (Some(reclaim), Some(lease), false) = (flight.reclaim, lease, succeeded) {
                self.author(&MeshEvent::LeaseRevokedByOwner {
                    job: job.0,
                    lease: lease.0,
                    reason: reclaim.reason,
                    at_ms: now_ms,
                })
                .await?;
                steps.push(Step::Reclaimed {
                    job,
                    lease,
                    reason: reclaim.reason,
                    stopped_at,
                });
                continue;
            }

            match outcome {
                Ok(Ok(RunOutcome::Committed(output))) => {
                    let event = match lease {
                        Some(lease) => MeshEvent::JobCompletedUnderLease {
                            job: job.0,
                            lease: lease.0,
                            output,
                            at_ms: now_ms,
                        },
                        None => MeshEvent::JobDoneV2 {
                            job: job.0,
                            output,
                            at_ms: now_ms,
                        },
                    };
                    self.author(&event).await?;
                    steps.push(Step::Completed { job, lease });
                },
                Ok(Ok(RunOutcome::Inline(result))) => {
                    self.author(&MeshEvent::JobDone {
                        job: job.0,
                        result,
                        at_ms: now_ms,
                    })
                    .await?;
                    steps.push(Step::Completed { job, lease: None });
                },
                Ok(Err(error)) => {
                    let reason = release_reason(&error);
                    steps.push(self.give_back(job, lease, reason, now_ms).await?);
                },
                // A panicked run is a failed run; the ring should not wait for it.
                Err(_) => {
                    steps.push(
                        self.give_back(job, lease, ReleaseReason::Failed, now_ms)
                            .await?,
                    );
                },
            }
        }
        Ok(steps)
    }

    /// Hand a lease back so the job reopens for another device.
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

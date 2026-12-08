// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What a stopped run earned, kept until the author signs it (persona
//! document D61): a result the custodian could not sign while locked is
//! authored at unlock, if its lease still stands.

use mesh::{
    JobId, JobOutput, LeaseId, LeaseProgress, MeshEvent, MeshSyncError, ReclaimReason,
    ReleaseReason,
};
use muniment::Backend;

use crate::mesh_host::host::MeshHost;
use crate::mesh_host::inflight::still_held;
use crate::mesh_host::step::{HostError, Step};

/// What one stopped run is owed on the board.
pub(super) enum Earned {
    /// The owner reclaimed the device and the run stopped short.
    Revoked {
        lease: LeaseId,
        reason: ReclaimReason,
        stopped_at: LeaseProgress,
    },
    /// A V2 job's committed output.
    Committed {
        lease: Option<LeaseId>,
        output: Box<JobOutput>,
    },
    /// An M1 job's inline result.
    Inline(Vec<u8>),
    /// The run failed, so the job goes back.
    GivenBack {
        lease: Option<LeaseId>,
        reason: ReleaseReason,
    },
}

impl Earned {
    fn lease(&self) -> Option<LeaseId> {
        match self {
            Self::Revoked { lease, .. } => Some(*lease),
            Self::Committed { lease, .. } | Self::GivenBack { lease, .. } => *lease,
            Self::Inline(_) => None,
        }
    }
}

/// An outcome waiting to be authored.
pub(super) struct Held {
    pub job: JobId,
    pub earned: Earned,
    /// Authoring it was refused on an earlier pass.
    pub kept: bool,
}

impl<B: Backend + Clone + Send + Sync + 'static> MeshHost<B> {
    /// Author what stopped runs earned, oldest first, onto `steps`, stamped
    /// now. A signer's refusal is reported as [`Step::AuthoringRefused`] and
    /// keeps the outcome for the next tick; the rest of this tick goes on.
    /// An outcome kept over a refusal is dropped as [`Step::LeaseLost`] if
    /// its lease no longer stands: every peer would drop it too.
    pub(super) async fn author_earned(
        &mut self,
        now_ms: u64,
        steps: &mut Vec<Step>,
    ) -> Result<(), HostError> {
        let board = match self.earned.iter().any(|held| held.kept) {
            true => Some(self.synced.board().await?),
            false => None,
        };
        while let Some(mut held) = self.earned.pop_front() {
            if let (true, Some(board), Some(lease)) = (held.kept, &board, held.earned.lease())
                && !still_held(board, held.job, lease, &self.me, now_ms, &self.config.lease)
            {
                steps.push(Step::LeaseLost {
                    job: held.job,
                    lease,
                });
                continue;
            }
            match self.author_one(held.job, &held.earned, now_ms).await {
                Ok(step) => steps.push(step),
                Err(error) => {
                    held.kept = true;
                    self.earned.push_front(held);
                    return match error {
                        HostError::Sync(MeshSyncError::Signing(refusal)) => {
                            steps.push(Step::AuthoringRefused {
                                reason: refusal.to_string(),
                            });
                            Ok(())
                        },
                        other => Err(other),
                    };
                },
            }
        }
        Ok(())
    }

    async fn author_one(
        &mut self,
        job: JobId,
        earned: &Earned,
        now_ms: u64,
    ) -> Result<Step, HostError> {
        match earned {
            Earned::Revoked {
                lease,
                reason,
                stopped_at,
            } => {
                self.author(&MeshEvent::LeaseRevokedByOwner {
                    job: job.0,
                    lease: lease.0,
                    reason: *reason,
                    at_ms: now_ms,
                })
                .await?;
                Ok(Step::Reclaimed {
                    job,
                    lease: *lease,
                    reason: *reason,
                    stopped_at: *stopped_at,
                })
            },
            Earned::Committed { lease, output } => {
                let event = match lease {
                    Some(lease) => MeshEvent::JobCompletedUnderLease {
                        job: job.0,
                        lease: lease.0,
                        output: output.clone(),
                        at_ms: now_ms,
                    },
                    None => MeshEvent::JobDoneV2 {
                        job: job.0,
                        output: output.clone(),
                        at_ms: now_ms,
                    },
                };
                self.author(&event).await?;
                Ok(Step::Completed { job, lease: *lease })
            },
            Earned::Inline(result) => {
                self.author(&MeshEvent::JobDone {
                    job: job.0,
                    result: result.clone(),
                    at_ms: now_ms,
                })
                .await?;
                Ok(Step::Completed { job, lease: None })
            },
            Earned::GivenBack { lease, reason } => {
                self.give_back(job, *lease, *reason, now_ms).await
            },
        }
    }
}

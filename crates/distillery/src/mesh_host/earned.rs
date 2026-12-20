use mesh::{
    JobId, JobOutput, LeaseId, LeaseProgress, MeshEvent, MeshSyncError, ReclaimReason,
    ReleaseReason,
};
use muniment::Backend;

use crate::mesh_host::host::MeshHost;
use crate::mesh_host::inflight::still_held;
use crate::mesh_host::step::{HostError, Step};

pub(super) enum Earned {
    Revoked {
        lease: LeaseId,
        reason: ReclaimReason,
        stopped_at: LeaseProgress,
    },
    Committed {
        lease: Option<LeaseId>,
        output: Box<JobOutput>,
    },
    Inline(Vec<u8>),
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

pub(super) struct Held {
    pub job: JobId,
    pub earned: Earned,
    pub kept: bool,
}

impl<B: Backend + Clone + Send + Sync + 'static> MeshHost<B> {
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

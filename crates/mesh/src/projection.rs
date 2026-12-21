use crate::lease::{
    LapseWindow, LeaseEnd, LeaseId, LeaseProgress, LeaseRecord, LeaseTerms, ReclaimReason,
    ReleaseReason,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeasePolicy {
    pub max_skew_ms: u64,
}

impl Default for LeasePolicy {
    fn default() -> Self {
        Self {
            max_skew_ms: 60_000,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LapseReason {
    Expired,
    HeartbeatSilence,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeasePhase {
    Unleased,
    Open { epoch: u32 },
    Held {
        epoch: u32,
        lease: LeaseId,
        holder: [u8; 32],
        expires_at_ms: u64,
        last_seen_ms: u64,
        progress: LeaseProgress,
    },
    Released {
        epoch: u32,
        lease: LeaseId,
        holder: [u8; 32],
        reason: ReleaseReason,
        at_ms: u64,
    },
    Reclaimed {
        epoch: u32,
        lease: LeaseId,
        holder: [u8; 32],
        reason: ReclaimReason,
        at_ms: u64,
    },
    Lapsed {
        epoch: u32,
        lease: LeaseId,
        holder: [u8; 32],
        reason: LapseReason,
    },
    Done {
        epoch: u32,
        lease: LeaseId,
        holder: [u8; 32],
    },
}

impl LeasePhase {
    pub fn holder(&self) -> Option<[u8; 32]> {
        match self {
            Self::Unleased | Self::Open { .. } => None,
            Self::Held { holder, .. }
            | Self::Released { holder, .. }
            | Self::Reclaimed { holder, .. }
            | Self::Lapsed { holder, .. }
            | Self::Done { holder, .. } => Some(*holder),
        }
    }

    pub fn lease(&self) -> Option<LeaseId> {
        match self {
            Self::Unleased | Self::Open { .. } => None,
            Self::Held { lease, .. }
            | Self::Released { lease, .. }
            | Self::Reclaimed { lease, .. }
            | Self::Lapsed { lease, .. }
            | Self::Done { lease, .. } => Some(*lease),
        }
    }

    pub fn held_by(&self, me: &[u8; 32]) -> bool {
        matches!(self, Self::Held { holder, .. } if holder == me)
    }

    pub fn open_epoch(&self) -> Option<u32> {
        match self {
            Self::Open { epoch } => Some(*epoch),
            Self::Released { epoch, .. }
            | Self::Reclaimed { epoch, .. }
            | Self::Lapsed { epoch, .. } => Some(epoch + 1),
            Self::Unleased | Self::Held { .. } | Self::Done { .. } => None,
        }
    }
}

pub fn phase_at(
    record: &LeaseRecord,
    terms: Option<&LeaseTerms>,
    at_ms: u64,
    policy: &LeasePolicy,
) -> LeasePhase {
    let Some(terms) = terms else {
        return LeasePhase::Unleased;
    };
    let skew = policy.max_skew_ms;
    let Some(epoch) = record
        .epochs()
        .iter()
        .rev()
        .find(|epoch| epoch.granted_at_ms <= at_ms.saturating_add(skew))
    else {
        return LeasePhase::Open { epoch: 0 };
    };

    if let Some(end) = epoch
        .end
        .filter(|end| end.at_ms() <= at_ms.saturating_add(skew))
    {
        return match end {
            LeaseEnd::Released { reason, at_ms } => LeasePhase::Released {
                epoch: epoch.epoch,
                lease: epoch.lease,
                holder: epoch.holder,
                reason,
                at_ms,
            },
            LeaseEnd::Reclaimed { reason, at_ms } => LeasePhase::Reclaimed {
                epoch: epoch.epoch,
                lease: epoch.lease,
                holder: epoch.holder,
                reason,
                at_ms,
            },
            LeaseEnd::Completed { .. } => LeasePhase::Done {
                epoch: epoch.epoch,
                lease: epoch.lease,
                holder: epoch.holder,
            },
        };
    }

    let lapse = |reason| LeasePhase::Lapsed {
        epoch: epoch.epoch,
        lease: epoch.lease,
        holder: epoch.holder,
        reason,
    };
    match epoch.lapse_at(at_ms, terms, skew) {
        Some(LapseWindow::Expired) => lapse(LapseReason::Expired),
        Some(LapseWindow::Silent) => lapse(LapseReason::HeartbeatSilence),
        None => LeasePhase::Held {
            epoch: epoch.epoch,
            lease: epoch.lease,
            holder: epoch.holder,
            expires_at_ms: epoch.expires_at_ms,
            last_seen_ms: epoch.last_seen_ms,
            progress: epoch.progress,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lease::{LeaseEpoch, LeaseTerms};

    const HOLDER: [u8; 32] = [9; 32];
    const LEASE: LeaseId = LeaseId([1; 32]);

    fn terms() -> LeaseTerms {
        LeaseTerms::new(60_000, 10_000)
    }

    fn policy() -> LeasePolicy {
        LeasePolicy { max_skew_ms: 0 }
    }

    fn granted(end: Option<LeaseEnd>, last_seen_ms: u64) -> LeaseRecord {
        let mut record = LeaseRecord::default();
        record.push_epoch(LeaseEpoch {
            epoch: 0,
            lease: LEASE,
            holder: HOLDER,
            granted_at_ms: 1_000,
            expires_at_ms: 61_000,
            last_seen_ms,
            progress: LeaseProgress::default(),
            end,
        });
        record
    }

    #[test]
    fn a_job_without_terms_is_never_leased() {
        assert_eq!(
            phase_at(&LeaseRecord::default(), None, 5_000, &policy()),
            LeasePhase::Unleased
        );
        assert_eq!(LeasePhase::Unleased.open_epoch(), None);
    }

    #[test]
    fn an_ungranted_job_is_open_at_epoch_zero() {
        let phase = phase_at(&LeaseRecord::default(), Some(&terms()), 5_000, &policy());
        assert_eq!(phase, LeasePhase::Open { epoch: 0 });
        assert_eq!(phase.open_epoch(), Some(0));
    }

    #[test]
    fn the_same_facts_change_phase_only_with_the_observation_time() {
        let record = granted(None, 1_000);
        let terms = terms();
        assert!(phase_at(&record, Some(&terms), 20_000, &policy()).held_by(&HOLDER));
        assert_eq!(
            phase_at(&record, Some(&terms), 31_000, &policy()),
            LeasePhase::Lapsed {
                epoch: 0,
                lease: LEASE,
                holder: HOLDER,
                reason: LapseReason::HeartbeatSilence
            }
        );
        assert_eq!(
            phase_at(&record, Some(&terms), 61_000, &policy()),
            LeasePhase::Lapsed {
                epoch: 0,
                lease: LEASE,
                holder: HOLDER,
                reason: LapseReason::Expired
            }
        );
    }

    #[test]
    fn silence_and_expiry_boundaries_are_exact() {
        let record = granted(None, 1_000);
        let terms = terms();
        assert!(phase_at(&record, Some(&terms), 30_999, &policy()).held_by(&HOLDER));
        assert!(matches!(
            phase_at(&record, Some(&terms), 31_000, &policy()),
            LeasePhase::Lapsed {
                reason: LapseReason::HeartbeatSilence,
                ..
            }
        ));
        let beating = granted(None, 50_000);
        assert!(phase_at(&beating, Some(&terms), 60_999, &policy()).held_by(&HOLDER));
        assert!(matches!(
            phase_at(&beating, Some(&terms), 61_000, &policy()),
            LeasePhase::Lapsed {
                reason: LapseReason::Expired,
                ..
            }
        ));
    }

    #[test]
    fn skew_widens_both_boundaries_in_the_holders_favour() {
        let record = granted(None, 1_000);
        let terms = terms();
        let lenient = LeasePolicy { max_skew_ms: 5_000 };
        assert!(matches!(
            phase_at(&record, Some(&terms), 33_000, &policy()),
            LeasePhase::Lapsed { .. }
        ));
        assert!(
            phase_at(&record, Some(&terms), 33_000, &lenient).held_by(&HOLDER),
            "within skew the holder keeps the benefit of the doubt"
        );
    }

    #[test]
    fn a_future_dated_grant_is_not_live_yet() {
        let record = granted(None, 1_000);
        assert_eq!(
            phase_at(&record, Some(&terms()), 0, &policy()),
            LeasePhase::Open { epoch: 0 }
        );
    }

    #[test]
    fn ends_project_distinctly_and_reopen_the_next_epoch() {
        let terms = terms();
        let reclaimed = granted(
            Some(LeaseEnd::Reclaimed {
                reason: ReclaimReason::ForegroundActivity,
                at_ms: 20_000,
            }),
            10_000,
        );
        let phase = phase_at(&reclaimed, Some(&terms), 25_000, &policy());
        assert_eq!(
            phase,
            LeasePhase::Reclaimed {
                epoch: 0,
                lease: LEASE,
                holder: HOLDER,
                reason: ReclaimReason::ForegroundActivity,
                at_ms: 20_000
            }
        );
        assert_eq!(phase.open_epoch(), Some(1));

        let released = granted(
            Some(LeaseEnd::Released {
                reason: ReleaseReason::InputUnavailable,
                at_ms: 20_000,
            }),
            10_000,
        );
        assert!(matches!(
            phase_at(&released, Some(&terms), 25_000, &policy()),
            LeasePhase::Released {
                reason: ReleaseReason::InputUnavailable,
                ..
            }
        ));

        let done = granted(Some(LeaseEnd::Completed { at_ms: 20_000 }), 10_000);
        let phase = phase_at(&done, Some(&terms), 25_000, &policy());
        assert_eq!(
            phase,
            LeasePhase::Done {
                epoch: 0,
                lease: LEASE,
                holder: HOLDER
            }
        );
        assert_eq!(phase.open_epoch(), None, "a finished job is not re-let");
    }

    #[test]
    fn an_end_dated_ahead_of_the_observer_is_not_in_force_yet() {
        let reclaimed = granted(
            Some(LeaseEnd::Reclaimed {
                reason: ReclaimReason::Battery,
                at_ms: 40_000,
            }),
            35_000,
        );
        assert!(
            phase_at(&reclaimed, Some(&terms()), 36_000, &policy()).held_by(&HOLDER),
            "the lease still stands until its end fact comes round"
        );
    }
}

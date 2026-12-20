use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LeaseId(pub [u8; 32]);

pub const MAX_LEASE_DURATION_MS: u64 = 24 * 60 * 60 * 1000;
pub const MIN_HEARTBEAT_MS: u64 = 1_000;
pub const MAX_MISS_ALLOWANCE: u32 = 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseTerms {
    pub max_duration_ms: u64,
    pub heartbeat_ms: u64,
    pub miss_allowance: u32,
}

impl LeaseTerms {
    pub const fn new(max_duration_ms: u64, heartbeat_ms: u64) -> Self {
        Self {
            max_duration_ms,
            heartbeat_ms,
            miss_allowance: 3,
        }
    }

    pub fn validate(&self) -> Result<(), LeaseTermsError> {
        if self.max_duration_ms == 0 || self.max_duration_ms > MAX_LEASE_DURATION_MS {
            return Err(LeaseTermsError::Duration(self.max_duration_ms));
        }
        if self.heartbeat_ms < MIN_HEARTBEAT_MS || self.heartbeat_ms > self.max_duration_ms {
            return Err(LeaseTermsError::Heartbeat(self.heartbeat_ms));
        }
        if self.miss_allowance == 0 || self.miss_allowance > MAX_MISS_ALLOWANCE {
            return Err(LeaseTermsError::MissAllowance(self.miss_allowance));
        }
        Ok(())
    }

    pub fn silence_window_ms(&self) -> u64 {
        self.heartbeat_ms
            .saturating_mul(u64::from(self.miss_allowance))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LeaseTermsError {
    #[error("lease duration {0}ms is outside 1..={MAX_LEASE_DURATION_MS}")]
    Duration(u64),
    #[error("heartbeat interval {0}ms is below the floor or above the lease duration")]
    Heartbeat(u64),
    #[error("miss allowance {0} is outside 1..={MAX_MISS_ALLOWANCE}")]
    MissAllowance(u32),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LeaseActivity {
    Fetching,
    Preparing,
    #[default]
    Running,
    Checkpointing,
}

impl LeaseActivity {
    pub fn is_running(&self) -> bool {
        matches!(self, Self::Running)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseProgress {
    pub done: u64,
    pub total: u64,
    pub checkpoint_held: bool,
    #[serde(default, skip_serializing_if = "LeaseActivity::is_running")]
    pub activity: LeaseActivity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReleaseReason {
    Yielded,
    Failed,
    InputUnavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReclaimReason {
    ForegroundActivity,
    Battery,
    Thermal,
    Network,
    QuietHours,
    AtCapacity,
    PolicyChange,
    Manual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LeaseEnd {
    Released { reason: ReleaseReason, at_ms: u64 },
    Reclaimed { reason: ReclaimReason, at_ms: u64 },
    Completed { at_ms: u64 },
}

impl LeaseEnd {
    pub fn at_ms(&self) -> u64 {
        match self {
            Self::Released { at_ms, .. }
            | Self::Reclaimed { at_ms, .. }
            | Self::Completed { at_ms } => *at_ms,
        }
    }

    pub fn is_final(&self) -> bool {
        matches!(self, Self::Completed { .. })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseEpoch {
    pub epoch: u32,
    pub lease: LeaseId,
    pub holder: [u8; 32],
    pub granted_at_ms: u64,
    pub expires_at_ms: u64,
    pub last_seen_ms: u64,
    pub progress: LeaseProgress,
    pub end: Option<LeaseEnd>,
}

impl LeaseEpoch {
    pub fn boundary_ms(&self) -> u64 {
        self.end.map_or(self.expires_at_ms, |end| end.at_ms())
    }

    pub fn covers(&self, at_ms: u64) -> bool {
        at_ms >= self.granted_at_ms && at_ms <= self.expires_at_ms
    }

    pub fn lapse_at(&self, at_ms: u64, terms: &LeaseTerms, skew_ms: u64) -> Option<LapseWindow> {
        if at_ms >= self.expires_at_ms.saturating_add(skew_ms) {
            return Some(LapseWindow::Expired);
        }
        let silent_from = self
            .last_seen_ms
            .saturating_add(terms.silence_window_ms())
            .saturating_add(skew_ms);
        if at_ms >= silent_from {
            return Some(LapseWindow::Silent);
        }
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LapseWindow {
    Expired,
    Silent,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseRecord {
    epochs: Vec<LeaseEpoch>,
}

impl LeaseRecord {
    pub fn is_empty(&self) -> bool {
        self.epochs.is_empty()
    }

    pub fn epochs(&self) -> &[LeaseEpoch] {
        &self.epochs
    }

    pub fn current(&self) -> Option<&LeaseEpoch> {
        self.epochs.last()
    }

    pub fn epoch(&self, epoch: u32) -> Option<&LeaseEpoch> {
        self.epochs.iter().find(|e| e.epoch == epoch)
    }

    pub fn by_lease(&self, lease: LeaseId) -> Option<&LeaseEpoch> {
        self.epochs.iter().find(|e| e.lease == lease)
    }

    pub fn next_epoch(&self) -> Option<(u32, u64)> {
        match self.epochs.last() {
            None => Some((0, 0)),
            Some(last) if last.end.is_some_and(|end| end.is_final()) => None,
            Some(last) => Some((last.epoch + 1, last.boundary_ms())),
        }
    }

    pub fn accepts_grant(&self, epoch: u32, granted_at_ms: u64) -> bool {
        match self.next_epoch() {
            Some((next, boundary)) => epoch == next && granted_at_ms >= boundary,
            None => false,
        }
    }

    pub fn push_epoch(&mut self, epoch: LeaseEpoch) {
        self.epochs.push(epoch);
    }

    pub(crate) fn last_mut(&mut self) -> Option<&mut LeaseEpoch> {
        self.epochs.last_mut()
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GrantFact {
    pub operation: [u8; 32],
    pub author: [u8; 32],
    pub epoch: u32,
    pub granted_at_ms: u64,
    pub expires_at_ms: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LeaseFact {
    pub operation: [u8; 32],
    pub author: [u8; 32],
    pub lease: LeaseId,
    pub at_ms: u64,
    pub body: LeaseFactBody,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum LeaseFactBody {
    Heartbeat(LeaseProgress),
    End(LeaseEnd),
}

#[derive(Default)]
pub(crate) struct GatheredLeases {
    pub grants: BTreeMap<[u8; 32], GrantFact>,
    pub facts: BTreeMap<[u8; 32], LeaseFact>,
}

impl GatheredLeases {
    pub fn resolve(
        &self,
        mut record: LeaseRecord,
        terms: &LeaseTerms,
        winner_for: impl Fn(u64, u64) -> Option<[u8; 32]>,
    ) -> LeaseRecord {
        self.apply_facts(&mut record);
        let mut pending: Vec<&GrantFact> = self.grants.values().collect();
        pending.sort_by_key(|grant| (grant.epoch, grant.granted_at_ms, grant.operation));

        for grant in pending {
            if !record.accepts_grant(grant.epoch, grant.granted_at_ms) {
                continue;
            }
            if grant.expires_at_ms <= grant.granted_at_ms
                || grant.expires_at_ms - grant.granted_at_ms > terms.max_duration_ms
            {
                continue;
            }
            let boundary = record
                .next_epoch()
                .map(|(_, boundary)| boundary)
                .unwrap_or_default();
            if winner_for(boundary, grant.granted_at_ms) != Some(grant.author) {
                continue;
            }
            record.push_epoch(LeaseEpoch {
                epoch: grant.epoch,
                lease: LeaseId(grant.operation),
                holder: grant.author,
                granted_at_ms: grant.granted_at_ms,
                expires_at_ms: grant.expires_at_ms,
                last_seen_ms: grant.granted_at_ms,
                progress: LeaseProgress::default(),
                end: None,
            });
            self.apply_facts(&mut record);
        }
        record
    }

    fn apply_facts(&self, record: &mut LeaseRecord) {
        let Some(current) = record.last_mut() else {
            return;
        };
        let mut newest_heartbeat: Option<(u64, [u8; 32], LeaseProgress)> = None;
        let mut earliest_end: Option<(u64, [u8; 32], LeaseEnd)> = None;

        for fact in self.facts.values() {
            if fact.lease != current.lease
                || fact.author != current.holder
                || !current.covers(fact.at_ms)
            {
                continue;
            }
            match fact.body {
                LeaseFactBody::Heartbeat(progress) => {
                    let key = (fact.at_ms, fact.operation);
                    if newest_heartbeat.is_none_or(|(at, op, _)| key > (at, op)) {
                        newest_heartbeat = Some((fact.at_ms, fact.operation, progress));
                    }
                },
                LeaseFactBody::End(end) => {
                    let key = (fact.at_ms, fact.operation);
                    if earliest_end.is_none_or(|(at, op, _)| key < (at, op)) {
                        earliest_end = Some((fact.at_ms, fact.operation, end));
                    }
                },
            }
        }

        if let Some((at_ms, _, progress)) = newest_heartbeat {
            current.last_seen_ms = current.last_seen_ms.max(at_ms);
            current.progress = progress;
        }
        if let Some((_, _, end)) = earliest_end
            && current.end.is_none_or(|held| end.at_ms() < held.at_ms())
        {
            current.end = Some(end);
        }
        if let Some(end) = current.end {
            current.last_seen_ms = current.last_seen_ms.min(end.at_ms());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terms() -> LeaseTerms {
        LeaseTerms::new(60_000, 10_000)
    }

    #[test]
    fn terms_bound_duration_heartbeat_and_misses() {
        assert!(terms().validate().is_ok());
        assert_eq!(terms().silence_window_ms(), 30_000);

        let mut bad = terms();
        bad.max_duration_ms = 0;
        assert_eq!(bad.validate(), Err(LeaseTermsError::Duration(0)));
        bad.max_duration_ms = MAX_LEASE_DURATION_MS + 1;
        assert!(bad.validate().is_err());

        let mut fast = terms();
        fast.heartbeat_ms = MIN_HEARTBEAT_MS - 1;
        assert!(fast.validate().is_err());
        let mut slow = terms();
        slow.heartbeat_ms = slow.max_duration_ms + 1;
        assert!(slow.validate().is_err());

        let mut misses = terms();
        misses.miss_allowance = 0;
        assert_eq!(misses.validate(), Err(LeaseTermsError::MissAllowance(0)));
    }

    fn grant(op: u8, author: u8, epoch: u32, from: u64, to: u64) -> GrantFact {
        GrantFact {
            operation: [op; 32],
            author: [author; 32],
            epoch,
            granted_at_ms: from,
            expires_at_ms: to,
        }
    }

    fn gathered(grants: Vec<GrantFact>, facts: Vec<LeaseFact>) -> GatheredLeases {
        let mut out = GatheredLeases::default();
        for grant in grants {
            out.grants.insert(grant.operation, grant);
        }
        for fact in facts {
            out.facts.insert(fact.operation, fact);
        }
        out
    }

    #[test]
    fn the_chain_accepts_one_grant_per_epoch_from_the_claim_winner() {
        let record = gathered(vec![grant(1, 9, 0, 100, 1_000)], vec![]).resolve(
            LeaseRecord::default(),
            &terms(),
            |_, _| Some([9; 32]),
        );
        assert_eq!(record.epochs().len(), 1);
        assert_eq!(record.current().unwrap().holder, [9; 32]);
        assert_eq!(record.current().unwrap().lease, LeaseId([1; 32]));
        assert_eq!(record.next_epoch(), Some((1, 1_000)));
    }

    #[test]
    fn a_grant_from_a_non_winner_is_refused() {
        let record = gathered(vec![grant(1, 8, 0, 100, 1_000)], vec![]).resolve(
            LeaseRecord::default(),
            &terms(),
            |_, _| Some([9; 32]),
        );
        assert!(record.is_empty(), "only the claim winner may grant itself");
    }

    #[test]
    fn a_grant_wider_than_the_signed_envelope_is_refused() {
        let over = gathered(vec![grant(1, 9, 0, 0, 60_001)], vec![]);
        assert!(
            over.resolve(LeaseRecord::default(), &terms(), |_, _| Some([9; 32]))
                .is_empty()
        );
        let inverted = gathered(vec![grant(1, 9, 0, 500, 500)], vec![]);
        assert!(
            inverted
                .resolve(LeaseRecord::default(), &terms(), |_, _| Some([9; 32]))
                .is_empty()
        );
    }

    #[test]
    fn the_next_epoch_may_not_start_before_the_previous_one_ended() {
        let terms = terms();
        let early = gathered(
            vec![grant(1, 9, 0, 100, 1_000), grant(2, 8, 1, 999, 2_000)],
            vec![],
        );
        let record = early.resolve(LeaseRecord::default(), &terms, |from, _| {
            Some(if from == 0 { [9; 32] } else { [8; 32] })
        });
        assert_eq!(record.epochs().len(), 1, "epoch 1 overlapped epoch 0");

        let after = gathered(
            vec![grant(1, 9, 0, 100, 1_000), grant(2, 8, 1, 1_000, 2_000)],
            vec![],
        );
        let record = after.resolve(LeaseRecord::default(), &terms, |from, _| {
            Some(if from == 0 { [9; 32] } else { [8; 32] })
        });
        assert_eq!(record.epochs().len(), 2);
        assert_eq!(record.current().unwrap().holder, [8; 32]);
    }

    fn fact(op: u8, author: u8, lease: u8, at_ms: u64, body: LeaseFactBody) -> LeaseFact {
        LeaseFact {
            operation: [op; 32],
            author: [author; 32],
            lease: LeaseId([lease; 32]),
            at_ms,
            body,
        }
    }

    #[test]
    fn heartbeats_advance_last_seen_and_carry_progress() {
        let progress = LeaseProgress {
            done: 3,
            total: 10,
            checkpoint_held: true,
            activity: LeaseActivity::Running,
        };
        let record = gathered(
            vec![grant(1, 9, 0, 100, 1_000)],
            vec![
                fact(
                    2,
                    9,
                    1,
                    200,
                    LeaseFactBody::Heartbeat(LeaseProgress::default()),
                ),
                fact(3, 9, 1, 400, LeaseFactBody::Heartbeat(progress)),
            ],
        )
        .resolve(LeaseRecord::default(), &terms(), |_, _| Some([9; 32]));
        let epoch = record.current().unwrap();
        assert_eq!(epoch.last_seen_ms, 400);
        assert_eq!(epoch.progress, progress);
    }

    #[test]
    fn facts_from_the_wrong_author_or_outside_the_window_are_ignored() {
        let record = gathered(
            vec![grant(1, 9, 0, 100, 1_000)],
            vec![
                fact(
                    2,
                    8,
                    1,
                    500,
                    LeaseFactBody::Heartbeat(LeaseProgress {
                        done: 99,
                        total: 99,
                        checkpoint_held: false,
                        activity: LeaseActivity::Running,
                    }),
                ),
                fact(
                    3,
                    9,
                    1,
                    5_000,
                    LeaseFactBody::Heartbeat(LeaseProgress {
                        done: 5,
                        total: 10,
                        checkpoint_held: false,
                        activity: LeaseActivity::Running,
                    }),
                ),
            ],
        )
        .resolve(LeaseRecord::default(), &terms(), |_, _| Some([9; 32]));
        let epoch = record.current().unwrap();
        assert_eq!(epoch.last_seen_ms, 100, "neither fact counted");
        assert_eq!(epoch.progress, LeaseProgress::default());
    }

    #[test]
    fn the_earliest_end_wins_and_a_completion_closes_the_job() {
        let reclaimed = LeaseEnd::Reclaimed {
            reason: ReclaimReason::Battery,
            at_ms: 300,
        };
        let record = gathered(
            vec![grant(1, 9, 0, 100, 1_000)],
            vec![
                fact(
                    2,
                    9,
                    1,
                    600,
                    LeaseFactBody::End(LeaseEnd::Released {
                        reason: ReleaseReason::Yielded,
                        at_ms: 600,
                    }),
                ),
                fact(3, 9, 1, 300, LeaseFactBody::End(reclaimed)),
            ],
        )
        .resolve(LeaseRecord::default(), &terms(), |_, _| Some([9; 32]));
        assert_eq!(record.current().unwrap().end, Some(reclaimed));
        assert_eq!(record.next_epoch(), Some((1, 300)));

        let done = gathered(
            vec![grant(1, 9, 0, 100, 1_000)],
            vec![fact(
                2,
                9,
                1,
                400,
                LeaseFactBody::End(LeaseEnd::Completed { at_ms: 400 }),
            )],
        )
        .resolve(LeaseRecord::default(), &terms(), |_, _| Some([9; 32]));
        assert_eq!(
            done.next_epoch(),
            None,
            "a completed job takes no new lease"
        );
    }

    #[test]
    fn resolution_does_not_depend_on_gather_order() {
        let grants = vec![
            grant(3, 8, 1, 1_000, 2_000),
            grant(1, 9, 0, 100, 1_000),
            grant(9, 7, 1, 1_500, 2_500),
        ];
        let winner = |from: u64, _until: u64| Some(if from == 0 { [9; 32] } else { [8; 32] });
        let forward =
            gathered(grants.clone(), vec![]).resolve(LeaseRecord::default(), &terms(), winner);
        let mut reversed = grants;
        reversed.reverse();
        let backward = gathered(reversed, vec![]).resolve(LeaseRecord::default(), &terms(), winner);
        assert_eq!(forward, backward);
        assert_eq!(forward.epochs().len(), 2);
    }
}

use std::collections::BTreeMap;

use crate::board::JobState;
use crate::lease::{
    GatheredLeases, GrantFact, LeaseEnd, LeaseFact, LeaseFactBody, LeaseId, LeaseRecord,
};
use crate::spec::{JobOutput, JobSpec};
use crate::wire::JobKind;

pub(crate) struct Posted {
    pub kind: Option<JobKind>,
    pub payload: Option<Vec<u8>>,
    pub spec: Option<Box<JobSpec>>,
    pub by: [u8; 32],
}

pub(crate) enum ResultRecord {
    Inline(Vec<u8>),
    Committed(Box<JobOutput>),
}

#[derive(Clone, Copy)]
pub(crate) struct ClaimFact {
    pub author: [u8; 32],
    pub at_ms: u64,
}

pub(crate) struct CompletionFact {
    pub author: [u8; 32],
    pub lease: LeaseId,
    pub at_ms: u64,
    pub output: Box<JobOutput>,
}

impl Posted {
    pub fn resolve(&self, winner: [u8; 32], record: Option<&ResultRecord>) -> JobState {
        match (record, &self.spec) {
            (Some(ResultRecord::Inline(result)), None) => JobState::Done {
                winner,
                result: result.clone(),
            },
            (Some(ResultRecord::Committed(output)), Some(spec))
                if spec.lease.is_none() && output.validate_against(spec).is_ok() =>
            {
                JobState::Committed {
                    winner,
                    output: output.clone(),
                }
            },
            _ => JobState::Claimed { winner },
        }
    }
}

#[derive(Default)]
pub(crate) struct GatheredJobLeases {
    pub grants: BTreeMap<[u8; 32], GrantFact>,
    pub facts: BTreeMap<[u8; 32], LeaseFact>,
    pub completions: BTreeMap<[u8; 32], CompletionFact>,
}

impl GatheredJobLeases {
    pub fn resolve(
        &self,
        base: Option<LeaseRecord>,
        spec: &JobSpec,
        claims: &BTreeMap<[u8; 32], ClaimFact>,
    ) -> LeaseRecord {
        let Some(terms) = spec.lease.as_ref() else {
            return LeaseRecord::default();
        };
        let mut gathered = GatheredLeases {
            grants: self.grants.clone(),
            facts: self.facts.clone(),
        };
        for (operation, completion) in &self.completions {
            if completion.output.validate_against(spec).is_err() {
                continue;
            }
            gathered.facts.insert(
                *operation,
                LeaseFact {
                    operation: *operation,
                    author: completion.author,
                    lease: completion.lease,
                    at_ms: completion.at_ms,
                    body: LeaseFactBody::End(LeaseEnd::Completed {
                        at_ms: completion.at_ms,
                    }),
                },
            );
        }
        gathered.resolve(base.unwrap_or_default(), terms, |from_ms, until_ms| {
            claims
                .values()
                .find(|claim| claim.at_ms >= from_ms && claim.at_ms <= until_ms)
                .map(|claim| claim.author)
        })
    }

    pub fn completed_output<'a>(
        &'a self,
        record: &'a LeaseRecord,
    ) -> Option<([u8; 32], &'a JobOutput)> {
        let epoch = record
            .epochs()
            .iter()
            .find(|epoch| matches!(epoch.end, Some(LeaseEnd::Completed { .. })))?;
        let completion = self
            .completions
            .values()
            .find(|c| c.lease == epoch.lease && c.author == epoch.holder)?;
        Some((epoch.holder, &completion.output))
    }
}

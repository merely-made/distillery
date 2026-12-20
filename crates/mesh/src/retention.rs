use std::collections::{BTreeMap, HashSet};

use p2panda_core::cbor::encode_cbor;
use proofs::{BlobRef, Commitment, CommitmentDomain, Digest};
use serde::{Deserialize, Serialize};
use stickleback::CheckpointAuthority;

use crate::board::{JobBoard, JobId, JobState};
use crate::projection::{LeasePhase, LeasePolicy};
use crate::wire::MeshLogId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KeepBound {
    Forever,
    ForAgeMs(u64),
    UntilCheckpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AvailabilityPolicy {
    pub promised_floor: KeepBound,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PayloadRule {
    Keep,
    EraseTerminalAtCheckpoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErasurePolicy {
    pub privacy_ceiling: KeepBound,
    pub terminal_job_payload: PayloadRule,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PolicyRevision(pub [u8; 32]);

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogFrontier {
    pub author: [u8; 32],
    pub log_id: MeshLogId,
    pub seq_num: u64,
    pub operation: [u8; 32],
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobBoardSnapshot {
    pub jobs: Vec<crate::board::Job>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub devices: Option<crate::directory::DeviceDirectory>,
}

impl JobBoardSnapshot {
    pub fn from_board(board: &JobBoard) -> Self {
        Self {
            jobs: board.jobs().cloned().collect(),
            devices: (*board.devices() != crate::directory::DeviceDirectory::default())
                .then(|| board.devices().clone()),
        }
    }

    pub fn canonical_bytes(&self) -> Vec<u8> {
        encode_cbor(self).expect("a JobBoardSnapshot always CBOR-encodes")
    }

    pub fn live_leases(&self, at_ms: u64, policy: &LeasePolicy) -> Vec<JobId> {
        self.jobs
            .iter()
            .filter(|job| matches!(job.lease_at(at_ms, policy), LeasePhase::Held { .. }))
            .map(|job| job.id)
            .collect()
    }

    pub fn erase_terminal_payloads(&mut self) -> u64 {
        let mut erased = 0;
        for job in &mut self.jobs {
            if job.state.is_terminal() && job.payload.take().is_some() {
                erased += 1;
            }
        }
        erased
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetentionCheckpoint {
    pub version: u16,
    pub mesh_id: [u8; 32],
    pub policy_revision: PolicyRevision,
    pub authority_revision: Digest,
    pub frontier: Vec<LogFrontier>,
    pub snapshot: JobBoardSnapshot,
    pub snapshot_ref: BlobRef,
    pub snapshot_commitment: Commitment,
    pub at_ms: u64,
}

impl RetentionCheckpoint {
    pub fn new(
        mesh_id: [u8; 32],
        policy_revision: PolicyRevision,
        authority_revision: Digest,
        frontier: Vec<LogFrontier>,
        snapshot: JobBoardSnapshot,
        at_ms: u64,
    ) -> Self {
        let snapshot_bytes = snapshot.canonical_bytes();
        let snapshot_ref = BlobRef::blake3(&snapshot_bytes);
        let snapshot_commitment =
            Commitment::direct(CommitmentDomain::StorageCheckpoints, &snapshot_bytes);
        Self {
            version: if snapshot.devices.is_some() { 2 } else { 1 },
            mesh_id,
            policy_revision,
            authority_revision,
            frontier,
            snapshot,
            snapshot_ref,
            snapshot_commitment,
            at_ms,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshRetentionPolicy {
    pub revision: PolicyRevision,
    pub checkpoint_authority: [u8; 32],
    pub retired_authorities: Vec<[u8; 32]>,
    pub availability: AvailabilityPolicy,
    pub erasure: ErasurePolicy,
    pub lease: LeasePolicy,
}

impl MeshRetentionPolicy {
    pub fn validate_checkpoint(
        &self,
        expected_mesh: [u8; 32],
        author: [u8; 32],
        current: Option<&RetentionCheckpoint>,
        candidate: &RetentionCheckpoint,
    ) -> Result<(), CheckpointError> {
        self.validate(expected_mesh, author, current, candidate, false)
    }

    pub fn validate_stored_checkpoint(
        &self,
        expected_mesh: [u8; 32],
        author: [u8; 32],
        current: Option<&RetentionCheckpoint>,
        candidate: &RetentionCheckpoint,
    ) -> Result<(), CheckpointError> {
        self.validate(expected_mesh, author, current, candidate, true)
    }

    fn validate(
        &self,
        expected_mesh: [u8; 32],
        author: [u8; 32],
        current: Option<&RetentionCheckpoint>,
        candidate: &RetentionCheckpoint,
        stored: bool,
    ) -> Result<(), CheckpointError> {
        match (candidate.version, candidate.snapshot.devices.is_some()) {
            (1, false) | (2, true) => {},
            _ => return Err(CheckpointError::UnsupportedVersion(candidate.version)),
        }
        if candidate.mesh_id != expected_mesh {
            return Err(CheckpointError::ForeignMesh);
        }
        if !self.permits(author, &candidate.authority_revision, stored) {
            return Err(CheckpointError::UnauthorizedAuthority);
        }
        if candidate.policy_revision != self.revision {
            return Err(CheckpointError::StalePolicy);
        }
        if let Some(job) = candidate
            .snapshot
            .live_leases(candidate.at_ms, &self.lease)
            .first()
        {
            return Err(CheckpointError::LiveLease(*job));
        }
        let snapshot_bytes = candidate.snapshot.canonical_bytes();
        if !candidate.snapshot_ref.verifies(&snapshot_bytes) {
            return Err(CheckpointError::FalseSnapshotReference);
        }
        if !candidate
            .snapshot_commitment
            .verifies_direct(CommitmentDomain::StorageCheckpoints, &snapshot_bytes)
        {
            return Err(CheckpointError::FalseSnapshotCommitment);
        }
        validate_frontier(current, &candidate.frontier)
    }
}

impl CheckpointAuthority for MeshRetentionPolicy {
    fn authority_revision(&self) -> Digest {
        revision_of(&self.checkpoint_authority)
    }

    fn permits_checkpoint(&self, author: [u8; 32], named_revision: &Digest) -> bool {
        author == self.checkpoint_authority && *named_revision == self.authority_revision()
    }
}

impl MeshRetentionPolicy {
    fn permits(&self, author: [u8; 32], named_revision: &Digest, stored: bool) -> bool {
        self.permits_checkpoint(author, named_revision)
            || (stored
                && self.retired_authorities.contains(&author)
                && *named_revision == revision_of(&author))
    }
}

fn revision_of(authority: &[u8; 32]) -> Digest {
    let mut bytes = b"mere/mesh-checkpoint-authority/v1\0".to_vec();
    bytes.extend_from_slice(authority);
    Digest::blake3(&bytes)
}

fn validate_frontier(
    current: Option<&RetentionCheckpoint>,
    candidate: &[LogFrontier],
) -> Result<(), CheckpointError> {
    let mut next = BTreeMap::new();
    for entry in candidate {
        let key = (entry.author, entry.log_id);
        if next.insert(key, entry).is_some() {
            return Err(CheckpointError::DuplicateFrontier);
        }
    }
    let Some(current) = current else {
        return Ok(());
    };
    for previous in &current.frontier {
        let Some(candidate) = next.get(&(previous.author, previous.log_id)) else {
            return Err(CheckpointError::FrontierRewind);
        };
        if candidate.seq_num < previous.seq_num
            || (candidate.seq_num == previous.seq_num && candidate.operation != previous.operation)
        {
            return Err(CheckpointError::FrontierRewind);
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CheckpointError {
    #[error("unsupported checkpoint version {0}")]
    UnsupportedVersion(u16),
    #[error("checkpoint addresses another mesh")]
    ForeignMesh,
    #[error("checkpoint author is not the configured authority")]
    UnauthorizedAuthority,
    #[error("checkpoint names a stale policy revision")]
    StalePolicy,
    #[error("checkpoint snapshot blob reference is false")]
    FalseSnapshotReference,
    #[error("checkpoint snapshot commitment is false")]
    FalseSnapshotCommitment,
    #[error("checkpoint frontier contains a duplicate author/log")]
    DuplicateFrontier,
    #[error("checkpoint frontier would rewind accepted history")]
    FrontierRewind,
    #[error("checkpoint would strand a live lease's claim history")]
    LiveLease(JobId),
}

pub fn job_blobs(job: &crate::board::Job) -> Vec<BlobRef> {
    let inputs = job
        .spec
        .iter()
        .flat_map(|spec| spec.inputs.iter().map(|input| input.blob.clone()));
    let output = match &job.state {
        JobState::Committed { output, .. } => Some(output.blob.clone()),
        _ => None,
    };
    inputs.chain(output).collect()
}

pub fn collectable_blobs(
    checkpoint: Option<&RetentionCheckpoint>,
    current: &JobBoard,
) -> Vec<BlobRef> {
    let Some(checkpoint) = checkpoint else {
        return Vec::new();
    };

    let settled: HashSet<JobId> = checkpoint
        .snapshot
        .jobs
        .iter()
        .filter(|job| job.state.is_terminal())
        .map(|job| job.id)
        .collect();
    let protected: HashSet<BlobRef> = current
        .jobs()
        .filter(|job| !settled.contains(&job.id))
        .flat_map(job_blobs)
        .collect();
    let mut emitted = HashSet::new();

    checkpoint
        .snapshot
        .jobs
        .iter()
        .filter(|job| job.state.is_terminal())
        .flat_map(job_blobs)
        .filter(|blob| !protected.contains(blob) && emitted.insert(blob.clone()))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetentionEffect {
    LiveWithdrawal,
    BodyErased { count: u64 },
    BlobCollected { count: u64 },
    PrefixPruned { count: u64 },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Job, JobId, JobState};
    use crate::wire::JobKind;

    const MESH: [u8; 32] = [0x4d; 32];
    const AUTHORITY: [u8; 32] = [0xa1; 32];

    fn policy() -> MeshRetentionPolicy {
        MeshRetentionPolicy {
            revision: PolicyRevision([7; 32]),
            checkpoint_authority: AUTHORITY,
            retired_authorities: Vec::new(),
            availability: AvailabilityPolicy {
                promised_floor: KeepBound::Forever,
            },
            erasure: ErasurePolicy {
                privacy_ceiling: KeepBound::UntilCheckpoint,
                terminal_job_payload: PayloadRule::EraseTerminalAtCheckpoint,
            },
            lease: LeasePolicy { max_skew_ms: 0 },
        }
    }

    fn frontier(seq_num: u64, operation: u8) -> LogFrontier {
        LogFrontier {
            author: [3; 32],
            log_id: MeshLogId::Events,
            seq_num,
            operation: [operation; 32],
        }
    }

    fn checkpoint(frontier: Vec<LogFrontier>) -> RetentionCheckpoint {
        RetentionCheckpoint::new(
            MESH,
            policy().revision,
            policy().authority_revision(),
            frontier,
            JobBoardSnapshot::default(),
            10,
        )
    }

    #[test]
    fn rejects_false_proofs_foreign_space_stale_policy_and_wrong_authority() {
        let policy = policy();
        let valid = checkpoint(vec![frontier(2, 2)]);
        assert!(
            policy
                .validate_checkpoint(MESH, AUTHORITY, None, &valid)
                .is_ok()
        );

        let mut false_digest = valid.clone();
        false_digest.snapshot_ref.digest.bytes[0] ^= 1;
        assert_eq!(
            policy.validate_checkpoint(MESH, AUTHORITY, None, &false_digest),
            Err(CheckpointError::FalseSnapshotReference)
        );
        let mut false_commitment = valid.clone();
        false_commitment.snapshot_commitment.digest.bytes[0] ^= 1;
        assert_eq!(
            policy.validate_checkpoint(MESH, AUTHORITY, None, &false_commitment),
            Err(CheckpointError::FalseSnapshotCommitment)
        );

        let mut foreign = valid.clone();
        foreign.mesh_id = [9; 32];
        assert_eq!(
            policy.validate_checkpoint(MESH, AUTHORITY, None, &foreign),
            Err(CheckpointError::ForeignMesh)
        );

        let mut stale = valid.clone();
        stale.policy_revision = PolicyRevision([8; 32]);
        assert_eq!(
            policy.validate_checkpoint(MESH, AUTHORITY, None, &stale),
            Err(CheckpointError::StalePolicy)
        );
        assert_eq!(
            policy.validate_checkpoint(MESH, [4; 32], None, &valid),
            Err(CheckpointError::UnauthorizedAuthority)
        );
    }

    #[test]
    fn accepted_frontier_never_rewinds() {
        let policy = policy();
        let current = checkpoint(vec![frontier(4, 4)]);
        let rewound = checkpoint(vec![frontier(3, 3)]);
        assert_eq!(
            policy.validate_checkpoint(MESH, AUTHORITY, Some(&current), &rewound),
            Err(CheckpointError::FrontierRewind)
        );
        let advanced = checkpoint(vec![frontier(5, 5)]);
        assert!(
            policy
                .validate_checkpoint(MESH, AUTHORITY, Some(&current), &advanced)
                .is_ok()
        );
    }

    #[test]
    fn terminal_payload_erasure_keeps_compact_result() {
        let mut snapshot = JobBoardSnapshot {
            devices: None,
            jobs: vec![Job {
                id: JobId([1; 32]),
                kind: Some(JobKind::Echo),
                payload: Some(b"private input".to_vec()),
                spec: None,
                posted_by: [2; 32],
                state: JobState::Done {
                    winner: [3; 32],
                    result: b"result".to_vec(),
                },
                lease: Default::default(),
                next_claimants: Vec::new(),
            }],
        };
        assert_eq!(snapshot.erase_terminal_payloads(), 1);
        assert!(snapshot.jobs[0].payload.is_none());
        assert!(matches!(
            &snapshot.jobs[0].state,
            JobState::Done { result, .. } if result == b"result"
        ));
    }

    #[test]
    fn a_retired_authority_validates_only_a_stored_checkpoint() {
        let stored = checkpoint(vec![frontier(2, 2)]);
        let mut rotated = policy();
        rotated.checkpoint_authority = [0xb2; 32];
        rotated.retired_authorities = vec![AUTHORITY];
        assert!(rotated.validate_stored_checkpoint(MESH, AUTHORITY, None, &stored).is_ok());
        assert!(matches!(
            rotated.validate_checkpoint(MESH, AUTHORITY, None, &stored),
            Err(CheckpointError::UnauthorizedAuthority)
        ));
        assert!(matches!(
            policy().validate_stored_checkpoint(MESH, [0xb2; 32], None, &stored),
            Err(CheckpointError::UnauthorizedAuthority)
        ));
    }

    #[test]
    fn a_checkpoint_carrying_the_directory_is_version_two() {
        assert_eq!(checkpoint(vec![frontier(2, 2)]).version, 1);
        let snapshot = JobBoardSnapshot {
            jobs: Vec::new(),
            devices: Some(Default::default()),
        };
        let two = RetentionCheckpoint::new(
            MESH,
            policy().revision,
            policy().authority_revision(),
            vec![frontier(2, 2)],
            snapshot,
            10,
        );
        assert_eq!(two.version, 2);
        assert!(policy().validate_checkpoint(MESH, AUTHORITY, None, &two).is_ok());
        let mut mislabeled = two.clone();
        mislabeled.version = 1;
        assert!(matches!(
            policy().validate_checkpoint(MESH, AUTHORITY, None, &mislabeled),
            Err(CheckpointError::UnsupportedVersion(1))
        ));
    }
}

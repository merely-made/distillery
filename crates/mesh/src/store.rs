// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The mesh's store of record — muniment behind the p2panda-store adapter.
//!
//! [`MeshStore`] wraps [`stickleback::MunimentStore`]: one operation store that both
//! the [`JobBoard`] fold and the LogSync session read, backed by muniment — an
//! in-memory backend for tests, redb on a real device. [`MeshStore::accept`]
//! applies mesh policy, then persists the operation pointer, log entry, and
//! topic-to-log association in one backend batch. Everything accepted locally
//! or from a session is served to peers on the next round.
//!
//! This is the M1 plan's step-0 seam, now over the shared substrate: where the
//! mesh once carried p2panda-store's own SQLite store, it rides the same
//! muniment-backed adapter Murm and Standing converge on, so all three share one
//! store family (redb desktop, IndexedDB + OPFS in the browser).
//!
//! Each author has an event log and a checkpoint log under the mesh topic. An
//! event prefix can therefore disappear while the signed checkpoint operation
//! that authorizes it remains available.

use std::collections::BTreeMap;
use std::path::Path;

use muniment::{Backend, MemoryBackend, RedbBackend, StoreError};
use p2panda_core::{Hash, Operation, Topic, VerifyingKey};
use p2panda_store::topics::TopicStore;
use stickleback::{
    Admission, CheckpointAuthority, MunimentStore, OperationPolicy, OperationProcessor,
    ProcessError, ProcessOutcome, Reject, StoreTarget,
};

use crate::board::JobBoard;
use crate::retention::{
    CheckpointError, JobBoardSnapshot, LogFrontier, MeshRetentionPolicy, PayloadRule,
    RetentionCheckpoint,
};
use crate::wire::{MeshEvent, MeshExt, MeshLogId, from_operation};

/// A mesh store failure (the underlying muniment backend).
#[derive(Debug, thiserror::Error)]
pub enum MeshStoreError {
    #[error("mesh store: {0}")]
    Backend(#[from] StoreError),
    #[error(transparent)]
    Process(#[from] ProcessError),
    #[error("mesh retention: {0}")]
    Retention(String),
}

/// Latest accepted checkpoint and its signed operation identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredCheckpoint {
    pub operation: [u8; 32],
    pub checkpoint: RetentionCheckpoint,
}

/// Mesh addressing and body policy supplied to the shared processor.
#[derive(Clone, Copy)]
struct MeshPolicy<'a> {
    mesh_id: [u8; 32],
    retention: Option<&'a MeshRetentionPolicy>,
    current: Option<&'a StoredCheckpoint>,
}

impl OperationPolicy<MeshExt> for MeshPolicy<'_> {
    type LogId = MeshLogId;

    fn admit(&self, operation: &Operation<MeshExt>) -> Result<Admission<Self::LogId>, Reject> {
        if operation.header.extensions.mesh_id != self.mesh_id {
            return Err(Reject::new(
                "wrong-mesh",
                "operation addresses a different compute mesh",
            ));
        }
        let (_, event) = from_operation(operation)
            .map_err(|err| Reject::new("invalid-mesh-event", err.to_string()))?;
        let target = StoreTarget::new(Topic::from(self.mesh_id), event.log_id());
        match event {
            MeshEvent::RetentionCheckpoint { checkpoint } => {
                if operation.header.extensions.prune_flag.is_set() {
                    return Err(Reject::new(
                        "checkpoint-cannot-prune",
                        "checkpoint operations remain in their dedicated log",
                    ));
                }
                let policy = self.retention.ok_or_else(|| {
                    Reject::new(
                        "retention-unconfigured",
                        "this mesh has no configured retention policy",
                    )
                })?;
                policy
                    .validate_checkpoint(
                        self.mesh_id,
                        *operation.header.verifying_key.as_bytes(),
                        self.current.map(|stored| &stored.checkpoint),
                        &checkpoint,
                    )
                    .map_err(checkpoint_reject)?;
                // Only M1's inline inputs live in an operation body, so only
                // they are erasable this way. A V2 input is a blob; collecting
                // it is a blob-retention job, not a body erasure.
                let erased = checkpoint.snapshot.jobs.iter().filter_map(|job| {
                    (job.spec.is_none() && job.state.is_terminal() && job.payload.is_none())
                        .then_some(Hash::from(job.id.0))
                });
                Ok(Admission::keep(target).erasing_payloads(erased))
            },
            MeshEvent::HistoryPruned { checkpoint, .. } => {
                if !operation.header.extensions.prune_flag.is_set() {
                    return Err(Reject::new(
                        "missing-prune-flag",
                        "history-pruned event requires the p2panda prune flag",
                    ));
                }
                let current = self.current.ok_or_else(|| {
                    Reject::new(
                        "checkpoint-missing",
                        "no accepted checkpoint authorizes pruning",
                    )
                })?;
                if checkpoint != current.operation {
                    return Err(Reject::new(
                        "checkpoint-stale",
                        "history-pruned event does not name the latest accepted checkpoint",
                    ));
                }
                Ok(Admission::prune_before_current(target))
            },
            _ => {
                if operation.header.extensions.prune_flag.is_set() {
                    return Err(Reject::new(
                        "unexpected-prune-flag",
                        "only a history-pruned event may carry the prune flag",
                    ));
                }
                // V2 and M3 bodies carry attacker-supplied structure, so their
                // bounds are re-established here — before the operation is
                // stored, not when the board later folds it. Rules that need
                // the *job* (is this author the epoch's claim winner? does the
                // window fit the envelope?) belong to the fold, which has the
                // spec and the claim set; admission checks what one operation
                // can be judged on alone.
                match &event {
                    MeshEvent::JobPostedV2 { spec, .. } => {
                        spec.validate()
                            .map_err(|err| Reject::new("invalid-job-spec", err.to_string()))?;
                    },
                    MeshEvent::JobDoneV2 { output, .. }
                    | MeshEvent::JobCompletedUnderLease { output, .. } => {
                        output
                            .validate_self()
                            .map_err(|err| Reject::new("invalid-job-result", err.to_string()))?;
                    },
                    MeshEvent::LeaseGranted {
                        granted_at_ms,
                        expires_at_ms,
                        ..
                    } => {
                        if expires_at_ms <= granted_at_ms {
                            return Err(Reject::new(
                                "invalid-lease-window",
                                "a lease must expire after it is granted",
                            ));
                        }
                        if expires_at_ms - granted_at_ms > crate::lease::MAX_LEASE_DURATION_MS {
                            return Err(Reject::new(
                                "invalid-lease-window",
                                "lease window exceeds the longest a job may authorize",
                            ));
                        }
                    },
                    MeshEvent::DeviceAttested { attestation }
                        if !crate::directory::attests(
                            *operation.header.verifying_key.as_bytes(),
                            attestation,
                        ) =>
                    {
                        return Err(Reject::new(
                            "invalid-device-attestation",
                            "an attestation must be signed by the author's own master key",
                        ));
                    },
                    MeshEvent::DevicePresented {
                        persona_document,
                        device_document,
                    } => {
                        crate::directory::presents(
                            *operation.header.verifying_key.as_bytes(),
                            operation.header.extensions.persona,
                            persona_document,
                            device_document,
                        )
                        .map_err(|fault| Reject::new(fault.code(), fault.to_string()))?;
                    },
                    _ => {},
                }
                Ok(Admission::keep(target))
            },
        }
    }
}

fn checkpoint_reject(error: CheckpointError) -> Reject {
    let code = match error {
        CheckpointError::UnsupportedVersion(_) => "checkpoint-version",
        CheckpointError::ForeignMesh => "checkpoint-foreign-mesh",
        CheckpointError::UnauthorizedAuthority => "checkpoint-unauthorized",
        CheckpointError::StalePolicy => "checkpoint-stale-policy",
        CheckpointError::FalseSnapshotReference => "checkpoint-false-snapshot-ref",
        CheckpointError::FalseSnapshotCommitment => "checkpoint-false-commitment",
        CheckpointError::DuplicateFrontier => "checkpoint-duplicate-frontier",
        CheckpointError::FrontierRewind => "checkpoint-frontier-rewind",
        CheckpointError::LiveLease(_) => "checkpoint-live-lease",
    };
    Reject::new(code, error.to_string())
}

/// One retained operation beside its decoded event.
///
/// `from_operation` decodes a CBOR body, which is the most expensive thing any
/// of the read paths below does per operation. Checkpoint selection, the board
/// tail filter and the frontier scan each used to redo it over the whole mesh,
/// so the paths that need more than one of them decode once and pass the slice
/// down. Operations whose body is absent or malformed are dropped here, which
/// is what every one of those scans did individually.
struct DecodedOp<'a> {
    op: &'a Operation<MeshExt>,
    event: MeshEvent,
}

fn decode_ops(ops: &[Operation<MeshExt>]) -> Vec<DecodedOp<'_>> {
    ops.iter()
        .filter_map(|op| {
            let (_, event) = from_operation(op).ok()?;
            Some(DecodedOp { op, event })
        })
        .collect()
}

/// The mesh's operation store: insert once, serve to both the board fold and the
/// LogSync session. Clone-cheap (the muniment handle is shared). Generic over the
/// backend — [`MemoryBackend`] for tests and rehearsals, [`RedbBackend`] for a
/// durable device.
#[derive(Clone)]
pub struct MeshStore<B> {
    store: MunimentStore<B, MeshExt>,
    retention: Option<MeshRetentionPolicy>,
    pub(crate) watchers: crate::watch::Watchers<B>,
}

impl MeshStore<MemoryBackend> {
    /// An ephemeral in-memory store (tests, the `mesh-peer` rehearsal).
    pub fn in_memory() -> Self {
        Self {
            store: MunimentStore::new(MemoryBackend::new()),
            retention: None,
            watchers: Default::default(),
        }
    }

    pub fn in_memory_with_retention(retention: MeshRetentionPolicy) -> Self {
        Self {
            store: MunimentStore::new(MemoryBackend::new()),
            retention: Some(retention),
            watchers: Default::default(),
        }
    }
}

impl MeshStore<RedbBackend> {
    /// A durable store backed by a redb database at `path`, created if missing.
    pub fn at_path(path: impl AsRef<Path>) -> Result<Self, MeshStoreError> {
        Ok(Self {
            store: MunimentStore::new(RedbBackend::open(path)?),
            retention: None,
            watchers: Default::default(),
        })
    }

    pub fn at_path_with_retention(
        path: impl AsRef<Path>,
        retention: MeshRetentionPolicy,
    ) -> Result<Self, MeshStoreError> {
        Ok(Self {
            store: MunimentStore::new(RedbBackend::open(path)?),
            retention: Some(retention),
            watchers: Default::default(),
        })
    }
}

impl<B: Backend + Clone> MeshStore<B> {
    /// A clone of the underlying store, for `LogSync::builder` (which takes the
    /// store by value and reconciles through its trait surface).
    pub fn sync_store(&self) -> MunimentStore<B, MeshExt> {
        self.store.clone()
    }

    /// Validate, persist, and index one operation. Returns `true` when it is new,
    /// `false` when it was already present (idempotent on the hash — re-delivery
    /// during sync is normal, not an error).
    ///
    /// This convenience uses the operation's addressed mesh. A session receiving
    /// from an expected mesh uses [`accept`](Self::accept) so cross-mesh replay is
    /// rejected before mutation.
    pub async fn insert(&self, op: &Operation<MeshExt>) -> Result<bool, MeshStoreError> {
        self.accept(op.header.extensions.mesh_id, op).await
    }

    /// Run the shared policy-before-insert path for an expected mesh.
    pub async fn accept(
        &self,
        mesh_id: [u8; 32],
        op: &Operation<MeshExt>,
    ) -> Result<bool, MeshStoreError> {
        Ok(self.accept_outcome(mesh_id, op).await?.inserted())
    }

    /// Accept one operation and report each durable retention effect.
    pub async fn accept_outcome(
        &self,
        mesh_id: [u8; 32],
        op: &Operation<MeshExt>,
    ) -> Result<ProcessOutcome, MeshStoreError> {
        let current = self.latest_checkpoint(mesh_id).await?;
        let processor = OperationProcessor::new(
            self.store.clone(),
            MeshPolicy {
                mesh_id,
                retention: self.retention.as_ref(),
                current: current.as_ref(),
            },
        );
        let outcome = processor.process(op).await?;
        if outcome.inserted() {
            self.watchers.tell(self, mesh_id, op).await;
        }
        Ok(outcome)
    }

    /// Fetch a retained operation, including whether its payload is present.
    pub async fn operation(&self, id: &Hash) -> Result<Option<Operation<MeshExt>>, MeshStoreError> {
        Ok(self.store.get_operation(id).await?)
    }

    /// The latest operation in `author`'s log on this mesh — the seq/backlink
    /// source for authoring the next one. `None` for a first-ever event.
    pub async fn latest(
        &self,
        author: &VerifyingKey,
        _mesh_id: [u8; 32],
    ) -> Result<Option<Operation<MeshExt>>, MeshStoreError> {
        self.latest_in(author, MeshLogId::Events).await
    }

    pub async fn latest_in(
        &self,
        author: &VerifyingKey,
        log_id: MeshLogId,
    ) -> Result<Option<Operation<MeshExt>>, MeshStoreError> {
        Ok(self.store.get_latest_entry(author, &log_id).await?)
    }

    /// Every operation on `mesh_id`, across all known authors' logs — the board
    /// fold's input.
    pub async fn ops(&self, mesh_id: [u8; 32]) -> Result<Vec<Operation<MeshExt>>, MeshStoreError> {
        self.ops_in(mesh_id, None).await
    }

    /// Every operation on `mesh_id`, optionally narrowed to one log.
    async fn ops_in(
        &self,
        mesh_id: [u8; 32],
        want: Option<MeshLogId>,
    ) -> Result<Vec<Operation<MeshExt>>, MeshStoreError> {
        let logs: BTreeMap<VerifyingKey, Vec<MeshLogId>> =
            self.store.resolve(&Topic::from(mesh_id)).await?;
        let mut out = Vec::new();
        for (author, log_ids) in logs {
            for log_id in log_ids {
                if want.is_some_and(|want| want != log_id) {
                    continue;
                }
                if let Some(entries) = self
                    .store
                    .get_log_entries(&author, &log_id, None, None)
                    .await?
                {
                    out.extend(entries.into_iter().map(|(op, _raw_header)| op));
                }
            }
        }
        Ok(out)
    }

    /// Fold the store's view of `mesh_id` into its [`JobBoard`].
    pub async fn board(&self, mesh_id: [u8; 32]) -> Result<JobBoard, MeshStoreError> {
        let ops = self.ops(mesh_id).await?;
        let decoded = decode_ops(&ops);
        let current = self.latest_checkpoint_from_decoded(mesh_id, &decoded)?;
        Ok(self.board_from(mesh_id, &decoded, current.as_ref()))
    }

    /// The board fold over an already-decoded mesh, under an already-selected
    /// checkpoint. Callers that need the checkpoint or the decoded events for
    /// their own work share them with the fold rather than recomputing both.
    fn board_from(
        &self,
        mesh_id: [u8; 32],
        decoded: &[DecodedOp<'_>],
        current: Option<&StoredCheckpoint>,
    ) -> JobBoard {
        let Some(stored) = current else {
            return JobBoard::fold(mesh_id, decoded.iter().map(|decoded| decoded.op));
        };
        let frontier: BTreeMap<_, _> = stored
            .checkpoint
            .frontier
            .iter()
            .map(|entry| ((entry.author, entry.log_id), entry.seq_num))
            .collect();
        let tail = decoded
            .iter()
            .filter(|decoded| {
                frontier
                    .get(&(
                        *decoded.op.header.verifying_key.as_bytes(),
                        decoded.event.log_id(),
                    ))
                    .is_none_or(|seq| u64::from(decoded.op.header.seq_num) > *seq)
            })
            .map(|decoded| decoded.op);
        JobBoard::fold_from_snapshot(mesh_id, &stored.checkpoint.snapshot, tail)
    }

    /// Blobs this device may stop holding — jobs the mesh has agreed are
    /// finished, by way of an accepted checkpoint.
    ///
    /// Empty until a checkpoint exists. A device that has never agreed anything
    /// with its ring keeps everything, which is the fail-closed answer.
    pub async fn collectable_blobs(
        &self,
        mesh_id: [u8; 32],
    ) -> Result<Vec<proofs::BlobRef>, MeshStoreError> {
        let ops = self.ops(mesh_id).await?;
        let decoded = decode_ops(&ops);
        let current = self.latest_checkpoint_from_decoded(mesh_id, &decoded)?;
        let board = self.board_from(mesh_id, &decoded, current.as_ref());
        Ok(crate::retention::collectable_blobs(
            current.as_ref().map(|stored| &stored.checkpoint),
            &board,
        ))
    }

    pub async fn latest_checkpoint(
        &self,
        mesh_id: [u8; 32],
    ) -> Result<Option<StoredCheckpoint>, MeshStoreError> {
        // Admission addresses a checkpoint to `MeshLogId::Checkpoints`, so that
        // log holds every accepted one. Reading it alone keeps the accept path
        // off a whole-mesh read and decode for each operation admitted.
        let ops = self.ops_in(mesh_id, Some(MeshLogId::Checkpoints)).await?;
        self.latest_checkpoint_from_decoded(mesh_id, &decode_ops(&ops))
    }

    fn latest_checkpoint_from_decoded(
        &self,
        mesh_id: [u8; 32],
        decoded: &[DecodedOp<'_>],
    ) -> Result<Option<StoredCheckpoint>, MeshStoreError> {
        let Some(policy) = self.retention.as_ref() else {
            return Ok(None);
        };
        let mut checkpoints: Vec<_> = decoded
            .iter()
            .filter_map(|decoded| match &decoded.event {
                MeshEvent::RetentionCheckpoint { checkpoint } => {
                    Some((decoded.op, checkpoint.as_ref()))
                },
                _ => None,
            })
            .collect();
        checkpoints.sort_by_key(|(op, _)| op.header.seq_num);
        let mut current: Option<StoredCheckpoint> = None;
        for (op, checkpoint) in checkpoints {
            policy
                .validate_stored_checkpoint(
                    mesh_id,
                    *op.header.verifying_key.as_bytes(),
                    current.as_ref().map(|stored| &stored.checkpoint),
                    checkpoint,
                )
                .map_err(|error| MeshStoreError::Retention(error.to_string()))?;
            current = Some(StoredCheckpoint {
                operation: *op.hash.as_bytes(),
                checkpoint: checkpoint.clone(),
            });
        }
        Ok(current)
    }

    pub async fn build_checkpoint(
        &self,
        mesh_id: [u8; 32],
        at_ms: u64,
    ) -> Result<RetentionCheckpoint, MeshStoreError> {
        let policy = self.retention.as_ref().ok_or_else(|| {
            MeshStoreError::Retention("this mesh has no configured retention policy".into())
        })?;
        let ops = self.ops(mesh_id).await?;
        let decoded = decode_ops(&ops);
        let current = self.latest_checkpoint_from_decoded(mesh_id, &decoded)?;
        let board = self.board_from(mesh_id, &decoded, current.as_ref());
        let mut snapshot = JobBoardSnapshot::from_board(&board);
        if policy.erasure.terminal_job_payload == PayloadRule::EraseTerminalAtCheckpoint {
            snapshot.erase_terminal_payloads();
        }
        // Refuse here as well as on the accept path, so a host does not author
        // a checkpoint every one of its peers is going to reject.
        if let Some(job) = snapshot.live_leases(at_ms, &policy.lease).first() {
            return Err(MeshStoreError::Retention(
                CheckpointError::LiveLease(*job).to_string(),
            ));
        }
        let mut frontier: BTreeMap<_, _> = current
            .iter()
            .flat_map(|stored| stored.checkpoint.frontier.iter().cloned())
            .map(|entry| ((entry.author, entry.log_id), entry))
            .collect();
        for decoded in &decoded {
            let log_id = decoded.event.log_id();
            if log_id != MeshLogId::Events {
                continue;
            }
            let key = (*decoded.op.header.verifying_key.as_bytes(), log_id);
            let entry = LogFrontier {
                author: key.0,
                log_id,
                seq_num: u64::from(decoded.op.header.seq_num),
                operation: *decoded.op.hash.as_bytes(),
            };
            frontier.insert(key, entry);
        }
        Ok(RetentionCheckpoint::new(
            mesh_id,
            policy.revision,
            policy.authority_revision(),
            frontier.into_values().collect(),
            snapshot,
            at_ms,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::JobState;
    use crate::retention::{
        AvailabilityPolicy, ErasurePolicy, KeepBound, MeshRetentionPolicy, PayloadRule,
        PolicyRevision,
    };
    use crate::wire::in_process::{to_operation, to_prune_operation};
    use crate::wire::{JobKind, MeshEvent};
    use identity::{Ed25519Keypair, IdentityProvider, InMemoryProvider};

    const MESH: [u8; 32] = [0x4d; 32];

    fn keypair(seed: u8) -> Ed25519Keypair {
        InMemoryProvider::from_seed([seed; 32])
            .derive_keypair(b"mesh-store")
            .unwrap()
    }

    fn retention(authority: &Ed25519Keypair) -> MeshRetentionPolicy {
        MeshRetentionPolicy {
            revision: PolicyRevision([7; 32]),
            checkpoint_authority: authority.public_key().to_bytes(),
            retired_authorities: Vec::new(),
            availability: AvailabilityPolicy {
                promised_floor: KeepBound::Forever,
            },
            erasure: ErasurePolicy {
                privacy_ceiling: KeepBound::UntilCheckpoint,
                terminal_job_payload: PayloadRule::EraseTerminalAtCheckpoint,
            },
            lease: crate::projection::LeasePolicy { max_skew_ms: 0 },
        }
    }

    fn posted(kp: &Ed25519Keypair) -> Operation<MeshExt> {
        to_operation(
            kp,
            MESH,
            &MeshEvent::JobPosted {
                kind: JobKind::Echo,
                payload: b"store".to_vec(),
                nonce: 0,
                at_ms: 1,
            },
            0,
            None,
        )
    }

    #[tokio::test]
    async fn insert_is_idempotent_and_feeds_the_board() {
        let store = MeshStore::in_memory();
        let kp = keypair(1);
        let op = posted(&kp);

        assert!(store.insert(&op).await.unwrap(), "first insert is new");
        assert!(!store.insert(&op).await.unwrap(), "re-insert is a no-op");

        let ops = store.ops(MESH).await.unwrap();
        assert_eq!(ops.len(), 1);
        assert_eq!(ops[0], op);

        let board = store.board(MESH).await.unwrap();
        let job = board.jobs().next().expect("the posted job folds in");
        assert_eq!(job.state, JobState::Posted);
    }

    #[tokio::test]
    async fn latest_walks_the_author_log() {
        let store = MeshStore::in_memory();
        let kp = keypair(1);
        let author = {
            use p2panda_core::SigningKey;
            SigningKey::from_bytes(&kp.to_seed()).verifying_key()
        };

        assert!(store.latest(&author, MESH).await.unwrap().is_none());

        let op0 = posted(&kp);
        store.insert(&op0).await.unwrap();
        let op1 = to_operation(
            &kp,
            MESH,
            &MeshEvent::JobClaimed {
                job: *op0.hash.as_bytes(),
                at_ms: 2,
            },
            1,
            Some(*op0.hash.as_bytes()),
        );
        store.insert(&op1).await.unwrap();

        let latest = store.latest(&author, MESH).await.unwrap().unwrap();
        assert_eq!(latest.header.seq_num, 1);
        assert_eq!(latest.hash, op1.hash);
    }

    #[tokio::test]
    async fn two_in_memory_stores_do_not_share_state() {
        let a = MeshStore::in_memory();
        let b = MeshStore::in_memory();
        a.insert(&posted(&keypair(1))).await.unwrap();
        assert_eq!(a.ops(MESH).await.unwrap().len(), 1);
        assert!(b.ops(MESH).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn rejection_precedes_every_store_mutation() {
        let store = MeshStore::in_memory();
        let mut wrong_mesh = posted(&keypair(1));
        wrong_mesh.header.extensions.mesh_id = [0xff; 32];

        assert!(store.accept(MESH, &wrong_mesh).await.is_err());
        assert!(store.ops(MESH).await.unwrap().is_empty());
        assert!(store.ops([0xff; 32]).await.unwrap().is_empty());

        let other = [0xaa; 32];
        let valid_other = to_operation(
            &keypair(2),
            other,
            &MeshEvent::JobPosted {
                kind: JobKind::Echo,
                payload: b"other".to_vec(),
                nonce: 1,
                at_ms: 1,
            },
            0,
            None,
        );
        assert!(store.accept(MESH, &valid_other).await.is_err());
        assert!(store.ops(MESH).await.unwrap().is_empty());
        assert!(store.ops(other).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_malformed_v2_spec_or_result_is_refused_before_mutation() {
        use crate::ident::{ImplementationId, ResourceId};
        use crate::spec::{DeterminismClass, JobInput, JobOutput, JobSpec, VerificationClass};
        use proofs::BlobRef;

        let store = MeshStore::in_memory();
        let kp = keypair(1);
        let good = JobSpec::simple(
            ResourceId::parse("esp.embed.lexical/v1").unwrap(),
            "texts",
            BlobRef::blake3(b"batch"),
            "vectors",
            4096,
            DeterminismClass::Exact,
        );

        let duplicate_names = {
            let mut spec = good.clone();
            spec.inputs.push(JobInput {
                name: "texts".to_string(),
                blob: BlobRef::blake3(b"other"),
            });
            spec
        };
        let oversized_grant = {
            let mut spec = good.clone();
            spec.output.max_bytes = crate::spec::MAX_OUTPUT_BYTES + 1;
            spec
        };
        let bad_slot_name = {
            let mut spec = good.clone();
            spec.output.name = "Vectors!".to_string();
            spec
        };

        for (n, spec) in [duplicate_names, oversized_grant, bad_slot_name]
            .into_iter()
            .enumerate()
        {
            let op = to_operation(
                &kp,
                MESH,
                &MeshEvent::JobPostedV2 {
                    spec: Box::new(spec),
                    nonce: n as u64,
                    at_ms: 1,
                },
                0,
                None,
            );
            assert!(store.accept(MESH, &op).await.is_err(), "spec case {n}");
        }

        // A result whose identities do not parse is refused on its own, before
        // any board is consulted.
        let forged: ResourceId = p2panda_core::cbor::decode_cbor(
            p2panda_core::cbor::encode_cbor(&"not an id")
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        let bad_result = to_operation(
            &kp,
            MESH,
            &MeshEvent::JobDoneV2 {
                job: [9; 32],
                output: Box::new(JobOutput {
                    name: "vectors".to_string(),
                    blob: BlobRef::blake3(b"x"),
                    resource: forged,
                    implementation: ImplementationId::parse("mesh.lexical.fnv1a/v1").unwrap(),
                    verification: VerificationClass::ExactBytes,
                }),
                at_ms: 2,
            },
            0,
            None,
        );
        assert!(store.accept(MESH, &bad_result).await.is_err());

        assert!(
            store.ops(MESH).await.unwrap().is_empty(),
            "nothing malformed reached the store"
        );

        // The well-formed spec goes through the same door and lands.
        let accepted = to_operation(
            &kp,
            MESH,
            &MeshEvent::JobPostedV2 {
                spec: Box::new(good),
                nonce: 9,
                at_ms: 1,
            },
            0,
            None,
        );
        assert!(store.accept(MESH, &accepted).await.unwrap());
        assert_eq!(store.board(MESH).await.unwrap().len(), 1);
    }

    /// H2's fail-closed rule. A checkpoint prunes the operations beneath its
    /// frontier — including the *claims* a later lease epoch needs to prove its
    /// grant came from the deterministic winner. Prune those and the lease chain
    /// can never advance again, so the checkpoint is refused while a lease is
    /// live rather than repaired afterwards.
    #[tokio::test]
    async fn a_live_lease_blocks_a_checkpoint_until_it_ends() {
        use crate::ident::ResourceId;
        use crate::lease::LeaseTerms;
        use crate::spec::{DeterminismClass, JobSpec};
        use proofs::BlobRef;

        let authority = keypair(1);
        let store = MeshStore::in_memory_with_retention(retention(&authority));
        let spec = JobSpec::simple(
            ResourceId::parse("mesh.delayed/v1").unwrap(),
            "payload",
            BlobRef::blake3(b"seed"),
            "result",
            64,
            DeterminismClass::Exact,
        )
        .leased(LeaseTerms::new(60_000, 10_000));

        let post = to_operation(
            &authority,
            MESH,
            &MeshEvent::JobPostedV2 {
                spec: Box::new(spec),
                nonce: 0,
                at_ms: 0,
            },
            0,
            None,
        );
        store.insert(&post).await.unwrap();
        let job = *post.hash.as_bytes();
        let claim = to_operation(
            &authority,
            MESH,
            &MeshEvent::JobClaimed { job, at_ms: 1_000 },
            1,
            Some(job),
        );
        store.insert(&claim).await.unwrap();
        let grant = to_operation(
            &authority,
            MESH,
            &MeshEvent::LeaseGranted {
                job,
                epoch: 0,
                granted_at_ms: 2_000,
                expires_at_ms: 62_000,
            },
            2,
            Some(*claim.hash.as_bytes()),
        );
        store.insert(&grant).await.unwrap();

        let refused = store.build_checkpoint(MESH, 3_000).await;
        assert!(
            refused
                .as_ref()
                .err()
                .is_some_and(|err| err.to_string().contains("live lease")),
            "a checkpoint while the lease runs is refused: {refused:?}"
        );

        // The same facts, observed after the signed window closes: nothing is
        // live, nothing would be stranded, and the checkpoint is allowed.
        assert!(
            store.build_checkpoint(MESH, 62_000).await.is_ok(),
            "an expired lease strands nothing"
        );
    }

    /// The same rule on the accept path, so one device cannot checkpoint a
    /// stranding frontier onto everybody else.
    #[tokio::test]
    async fn a_peers_checkpoint_that_would_strand_a_lease_is_refused() {
        use crate::board::{Claimant, Job, JobId};
        use crate::ident::ResourceId;
        use crate::lease::{LeaseEpoch, LeaseId, LeaseProgress, LeaseRecord, LeaseTerms};
        use crate::spec::{DeterminismClass, JobSpec};
        use proofs::BlobRef;

        let authority = keypair(1);
        let policy = retention(&authority);
        let spec = JobSpec::simple(
            ResourceId::parse("mesh.delayed/v1").unwrap(),
            "payload",
            BlobRef::blake3(b"seed"),
            "result",
            64,
            DeterminismClass::Exact,
        )
        .leased(LeaseTerms::new(60_000, 10_000));

        let mut lease = LeaseRecord::default();
        lease.push_epoch(LeaseEpoch {
            epoch: 0,
            lease: LeaseId([5; 32]),
            holder: [6; 32],
            granted_at_ms: 2_000,
            expires_at_ms: 62_000,
            last_seen_ms: 2_000,
            progress: LeaseProgress::default(),
            end: None,
        });
        let snapshot = JobBoardSnapshot {
            devices: None,
            jobs: vec![Job {
                id: JobId([1; 32]),
                kind: None,
                payload: None,
                spec: Some(Box::new(spec)),
                posted_by: [2; 32],
                state: JobState::Claimed { winner: [6; 32] },
                lease,
                next_claimants: vec![Claimant {
                    author: [6; 32],
                    at_ms: 1_000,
                }],
            }],
        };
        let candidate = RetentionCheckpoint::new(
            MESH,
            policy.revision,
            policy.authority_revision(),
            vec![],
            snapshot,
            3_000,
        );
        assert!(matches!(
            policy.validate_checkpoint(MESH, authority.public_key().to_bytes(), None, &candidate),
            Err(CheckpointError::LiveLease(_))
        ));
    }

    /// Blobs stay until the *mesh* has agreed the job is finished, not merely
    /// until this device thinks so.
    #[tokio::test]
    async fn blobs_are_kept_until_an_accepted_checkpoint_says_the_job_is_done() {
        use crate::ident::{ImplementationId, ResourceId};
        use crate::spec::{DeterminismClass, JobOutput, JobSpec, VerificationClass};
        use proofs::BlobRef;

        let authority = keypair(1);
        let store = MeshStore::in_memory_with_retention(retention(&authority));
        let input = BlobRef::blake3(b"the input");
        let output_blob = BlobRef::blake3(b"the output");
        let resource = ResourceId::parse("mesh.echo/v1").unwrap();
        let spec = JobSpec::simple(
            resource.clone(),
            "payload",
            input.clone(),
            "result",
            64,
            DeterminismClass::Exact,
        );

        let post = to_operation(
            &authority,
            MESH,
            &MeshEvent::JobPostedV2 {
                spec: Box::new(spec),
                nonce: 0,
                at_ms: 0,
            },
            0,
            None,
        );
        store.insert(&post).await.unwrap();
        let job = *post.hash.as_bytes();
        let claim = to_operation(
            &authority,
            MESH,
            &MeshEvent::JobClaimed { job, at_ms: 1_000 },
            1,
            Some(job),
        );
        store.insert(&claim).await.unwrap();
        let done = to_operation(
            &authority,
            MESH,
            &MeshEvent::JobDoneV2 {
                job,
                output: Box::new(JobOutput {
                    name: "result".to_string(),
                    blob: output_blob.clone(),
                    resource,
                    implementation: ImplementationId::parse("mesh.echo.identity/v1").unwrap(),
                    verification: VerificationClass::ExactBytes,
                }),
                at_ms: 2_000,
            },
            2,
            Some(*claim.hash.as_bytes()),
        );
        store.insert(&done).await.unwrap();

        // The local board already says Committed. That is this device's own
        // opinion, and it is not enough to start dropping bytes.
        assert!(
            store
                .board(MESH)
                .await
                .unwrap()
                .jobs()
                .all(|job| job.state.is_terminal()),
            "the job is finished locally"
        );
        assert!(
            store.collectable_blobs(MESH).await.unwrap().is_empty(),
            "nothing is collectable before the mesh has agreed anything"
        );

        let checkpoint = store.build_checkpoint(MESH, 3_000).await.unwrap();
        let checkpoint_op = to_operation(
            &authority,
            MESH,
            &MeshEvent::RetentionCheckpoint {
                checkpoint: Box::new(checkpoint),
            },
            0,
            None,
        );
        assert!(store.accept(MESH, &checkpoint_op).await.unwrap());

        let collectable = store.collectable_blobs(MESH).await.unwrap();
        assert!(
            collectable.contains(&input) && collectable.contains(&output_blob),
            "both the granted input and the committed output are now droppable: \
             {collectable:?}"
        );

        // Content addressing means another job can name the same bytes. A job
        // posted after this checkpoint is not part of its agreement, so its
        // reference protects the shared input even though the older job was
        // settled. The older job's unshared output remains collectable.
        let tail = to_operation(
            &authority,
            MESH,
            &MeshEvent::JobPostedV2 {
                spec: Box::new(JobSpec::simple(
                    ResourceId::parse("mesh.echo/v1").unwrap(),
                    "payload",
                    input.clone(),
                    "result",
                    64,
                    DeterminismClass::Exact,
                )),
                nonce: 1,
                at_ms: 4_000,
            },
            3,
            Some(*done.hash.as_bytes()),
        );
        store.insert(&tail).await.unwrap();
        let collectable = store.collectable_blobs(MESH).await.unwrap();
        assert!(
            !collectable.contains(&input),
            "a post-checkpoint job still references the shared input"
        );
        assert!(
            collectable.contains(&output_blob),
            "an unrelated settled output remains collectable"
        );
    }

    #[tokio::test]
    async fn a_file_store_survives_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mesh.redb");
        let op = posted(&keypair(1));
        {
            let store = MeshStore::at_path(&path).unwrap();
            store.insert(&op).await.unwrap();
        }
        let reopened = MeshStore::at_path(&path).unwrap();
        let ops = reopened.ops(MESH).await.unwrap();
        assert_eq!(ops.len(), 1, "the op survives a close + reopen");
        assert_eq!(ops[0], op);
    }

    #[tokio::test]
    async fn checkpoint_survives_event_prefix_prune_and_replays_the_board() {
        let authority = keypair(1);
        let store = MeshStore::in_memory_with_retention(retention(&authority));
        let posted = posted(&authority);
        store.insert(&posted).await.unwrap();

        let checkpoint = store.build_checkpoint(MESH, 10).await.unwrap();
        let checkpoint_op = to_operation(
            &authority,
            MESH,
            &MeshEvent::RetentionCheckpoint {
                checkpoint: Box::new(checkpoint.clone()),
            },
            0,
            None,
        );
        assert!(store.accept(MESH, &checkpoint_op).await.unwrap());

        let prune = to_prune_operation(
            &authority,
            MESH,
            *checkpoint_op.hash.as_bytes(),
            11,
            1,
            Some(*posted.hash.as_bytes()),
        );
        assert!(store.accept(MESH, &prune).await.unwrap());

        let ops = store.ops(MESH).await.unwrap();
        assert_eq!(
            ops.len(),
            2,
            "checkpoint log and surviving prune point remain"
        );
        assert!(!ops.iter().any(|op| op.hash == posted.hash));
        assert!(ops.iter().any(|op| op.hash == checkpoint_op.hash));
        assert!(ops.iter().any(|op| op.hash == prune.hash));

        let retained = store.board(MESH).await.unwrap();
        assert_eq!(retained.len(), 1);
        assert_eq!(retained.jobs().next().unwrap().state, JobState::Posted);
        assert_eq!(
            store
                .latest_in(
                    &p2panda_core::SigningKey::from_bytes(&authority.to_seed()).verifying_key(),
                    MeshLogId::Checkpoints,
                )
                .await
                .unwrap()
                .unwrap()
                .hash,
            checkpoint_op.hash
        );

        let next_checkpoint = store.build_checkpoint(MESH, 12).await.unwrap();
        assert_eq!(next_checkpoint.frontier.len(), 1);
        assert_eq!(next_checkpoint.frontier[0].seq_num, 1);
        let next_checkpoint_op = to_operation(
            &authority,
            MESH,
            &MeshEvent::RetentionCheckpoint {
                checkpoint: Box::new(next_checkpoint),
            },
            1,
            Some(*checkpoint_op.hash.as_bytes()),
        );
        assert!(store.accept(MESH, &next_checkpoint_op).await.unwrap());
    }

    #[tokio::test]
    async fn checkpoint_atomically_erases_terminal_input_and_keeps_result() {
        let authority = keypair(1);
        let store = MeshStore::in_memory_with_retention(retention(&authority));
        let post = posted(&authority);
        store.insert(&post).await.unwrap();
        let claim = to_operation(
            &authority,
            MESH,
            &MeshEvent::JobClaimed {
                job: *post.hash.as_bytes(),
                at_ms: 2,
            },
            1,
            Some(*post.hash.as_bytes()),
        );
        store.insert(&claim).await.unwrap();
        let done = to_operation(
            &authority,
            MESH,
            &MeshEvent::JobDone {
                job: *post.hash.as_bytes(),
                result: b"kept result".to_vec(),
                at_ms: 3,
            },
            2,
            Some(*claim.hash.as_bytes()),
        );
        store.insert(&done).await.unwrap();

        let checkpoint = store.build_checkpoint(MESH, 10).await.unwrap();
        let checkpoint_op = to_operation(
            &authority,
            MESH,
            &MeshEvent::RetentionCheckpoint {
                checkpoint: Box::new(checkpoint),
            },
            0,
            None,
        );
        let outcome = store.accept_outcome(MESH, &checkpoint_op).await.unwrap();
        assert_eq!(outcome.erased_payloads(), 1);
        assert!(
            store
                .operation(&post.hash)
                .await
                .unwrap()
                .unwrap()
                .body
                .is_none(),
            "the signed post header remains while its input body is erased"
        );

        let board = store.board(MESH).await.unwrap();
        let job = board.jobs().next().unwrap();
        assert!(job.payload.is_none());
        assert!(matches!(
            &job.state,
            JobState::Done { result, .. } if result == b"kept result"
        ));
    }

    #[tokio::test]
    async fn unauthorized_or_false_checkpoint_leaves_store_unchanged() {
        let authority = keypair(1);
        let intruder = keypair(2);
        let store = MeshStore::in_memory_with_retention(retention(&authority));
        let checkpoint = store.build_checkpoint(MESH, 10).await.unwrap();

        let unauthorized = to_operation(
            &intruder,
            MESH,
            &MeshEvent::RetentionCheckpoint {
                checkpoint: Box::new(checkpoint.clone()),
            },
            0,
            None,
        );
        assert!(store.accept(MESH, &unauthorized).await.is_err());

        let mut false_checkpoint = checkpoint;
        false_checkpoint.snapshot_commitment.digest.bytes[0] ^= 1;
        let false_digest = to_operation(
            &authority,
            MESH,
            &MeshEvent::RetentionCheckpoint {
                checkpoint: Box::new(false_checkpoint),
            },
            0,
            None,
        );
        assert!(store.accept(MESH, &false_digest).await.is_err());
        assert!(store.ops(MESH).await.unwrap().is_empty());
    }
}

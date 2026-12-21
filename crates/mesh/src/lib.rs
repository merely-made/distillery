pub mod author;
pub mod board;
pub mod directory;
pub mod drop_export;
mod fold;
pub mod gate;
pub mod ident;
pub mod lease;
pub mod namespace;
#[cfg(any(test, feature = "fixtures"))]
pub mod persona_fixtures;
pub mod persona_mesh;
pub mod policy;
pub mod projection;
pub mod registry;
pub mod remote;
pub mod resource;
pub mod resources;
pub mod retention;
pub mod spec;
pub mod store;
pub mod sync;
pub mod watch;
pub mod wire;
pub mod worker;
pub mod writers;

pub use author::{MeshAuthor, SigningRefusal};
pub use board::{Job, JobBoard, JobId, JobState};
pub use directory::{DeviceDirectory, MESH_AUTHOR_SALT, PresentationFault, attests, presents};
pub use drop_export::{MeshDropPriorities, MeshDropPrivacy, MeshDropProfile, MeshDropSelector};
pub use gate::{Accepted, attestation_proof, mesh_gate};
pub use ident::{IdentError, ImplementationId, ResourceId};
pub use lease::{
    LeaseActivity, LeaseEnd, LeaseEpoch, LeaseId, LeaseProgress, LeaseRecord, LeaseTerms,
    LeaseTermsError, ReclaimReason, ReleaseReason,
};
pub use namespace::{
    BlobSink, BlobSource, JobNamespaceView, MemoryBlobSpace, NamespaceError, OutputCommit,
};
pub use persona_mesh::persona_mesh_id;
pub use policy::{DeviceConditions, DevicePolicy, NetworkClass, QuietHours};
pub use projection::{LapseReason, LeasePhase, LeasePolicy};
pub use proofs::{BlobRef, Commitment, CommitmentDomain, CommitmentScheme, Digest, DigestAlg};
pub use registry::{
    RegistryError, ResourceRegistry, RunError, Verdict, run_job, run_job_for, verify_output,
};
pub use remote::{
    MAX_REMOTE_SESSION_CREDENTIAL_BYTES, REMOTE_SESSION_CLAIM_VERSION, RemoteAdmission,
    RemoteClaimError, RemoteSessionClaim,
};
pub use resource::{
    Cancelled, Checkpoint, ControlSignal, JobControl, JobControlHandle, MeshResource, Prepared,
    ResourceDescriptor, ResourceError, RunContext,
};
pub use retention::{
    AvailabilityPolicy, CheckpointError, ErasurePolicy, JobBoardSnapshot, KeepBound, LogFrontier,
    MeshRetentionPolicy, PayloadRule, PolicyRevision, RetentionCheckpoint, RetentionEffect,
};
pub use spec::{
    CheckpointClass, ComputeClass, DeterminismClass, HostFacts, JobInput, JobOutput, JobSpec,
    OutputError, OutputGrant, ResourceRequirements, SpecError, VerificationClass,
};
pub use store::{MeshStore, MeshStoreError, StoredCheckpoint};
pub use sync::{MeshSyncError, SyncRound, SyncStatus, SyncedMesh};
pub use wire::{
    JobKind, MeshEvent, MeshExt, MeshLogId, WireError, from_operation, to_operation,
    to_prune_operation, verify,
};
pub use worker::{HostOffer, WorkerAction, next_action, next_action_with_availability};
pub use writers::Writers;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub const STAGE: &str = "pre-alpha";
#[cfg(feature = "admitted-ingress")]
pub mod ingress;

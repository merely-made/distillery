use mesh::{
    JobId, LeaseId, LeaseProgress, MeshStoreError, MeshSyncError, ReclaimReason, ReleaseReason,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    Claimed {
        job: JobId,
    },
    Granted {
        job: JobId,
        epoch: u32,
        lease: LeaseId,
    },
    Heartbeat {
        job: JobId,
        lease: LeaseId,
        progress: LeaseProgress,
    },
    Started {
        job: JobId,
        lease: Option<LeaseId>,
    },
    Completed {
        job: JobId,
        lease: Option<LeaseId>,
    },
    Released {
        job: JobId,
        lease: LeaseId,
        reason: ReleaseReason,
    },
    AwaitingStop {
        job: JobId,
    },
    Reclaimed {
        job: JobId,
        lease: LeaseId,
        reason: ReclaimReason,
        stopped_at: LeaseProgress,
    },
    LeaseLost {
        job: JobId,
        lease: LeaseId,
    },
    InputHeld { job: JobId, blob: mesh::BlobRef },
    Delivered {
        job: JobId,
        blob: mesh::BlobRef,
        from: [u8; 32],
        attempts: u32,
        elapsed_ms: u64,
    },
    DeliveryFailed {
        job: JobId,
        blob: mesh::BlobRef,
        attempts: u32,
        reason: String,
        elapsed_ms: u64,
    },
    DeliveryStopped { job: JobId, blob: mesh::BlobRef },
    AuthoringRefused {
        reason: String,
    },
    Idle,
}

#[derive(Debug, thiserror::Error)]
pub enum HostError {
    #[error(transparent)]
    Sync(#[from] MeshSyncError),
    #[error(transparent)]
    Store(#[from] MeshStoreError),
}

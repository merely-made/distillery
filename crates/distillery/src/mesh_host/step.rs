// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What one tick did, and why a tick can fail.

use mesh::{
    JobId, LeaseId, LeaseProgress, MeshStoreError, MeshSyncError, ReclaimReason, ReleaseReason,
};

/// What one tick did. Returned rather than logged so a caller — a test, a UI,
/// a status pane — can see the supervisor's actual behaviour instead of
/// inferring it.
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
    /// A run started, off the decision loop.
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
    /// The owner asked for the device back; the run has been signalled but has
    /// not stopped yet. No revoke is authored while this is the answer.
    AwaitingStop {
        job: JobId,
    },
    /// The run stopped and the revoke is now on the wire. `stopped_at` is what
    /// the run had actually done when it let go.
    Reclaimed {
        job: JobId,
        lease: LeaseId,
        reason: ReclaimReason,
        stopped_at: LeaseProgress,
    },
    /// This device was running under a lease it no longer holds, so the run was
    /// abandoned. Nothing is authored: a lease that lost is a lease that was
    /// never this device's to report on.
    LeaseLost {
        job: JobId,
        lease: LeaseId,
    },
    /// A job input was already on this device, so nothing was fetched.
    InputHeld { job: JobId, blob: mesh::BlobRef },
    /// A job input was fetched from the device at carrier key `from` and
    /// verified. `attempts` counts every try across peers.
    Delivered {
        job: JobId,
        blob: mesh::BlobRef,
        from: [u8; 32],
        attempts: u32,
        elapsed_ms: u64,
    },
    /// A job input could not be fetched within the settings. The run goes on
    /// and fails on the missing blob, which the ring reads as
    /// `InputUnavailable`.
    DeliveryFailed {
        job: JobId,
        blob: mesh::BlobRef,
        attempts: u32,
        reason: String,
        elapsed_ms: u64,
    },
    /// The owner reclaimed the device while an input was being fetched.
    DeliveryStopped { job: JobId, blob: mesh::BlobRef },
    /// The author's signer refused, as a locked custodian does (persona
    /// document D60). Nothing was stored or published; heartbeats stop, so
    /// this device's leases lapse. What a stopped run earned is kept and
    /// authored once the signer signs again (D61).
    AuthoringRefused {
        /// The signer's reason, in its words.
        reason: String,
    },
    Idle,
}

/// A supervisor failure. Job failures are not errors — they are [`Step`]s.
#[derive(Debug, thiserror::Error)]
pub enum HostError {
    #[error(transparent)]
    Sync(#[from] MeshSyncError),
    #[error(transparent)]
    Store(#[from] MeshStoreError),
}

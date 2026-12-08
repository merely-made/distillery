// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What a blob delivery is allowed to take, and the record it leaves (P6, D57
//! and D59).
//!
//! A fetch runs inside a spawned run, off the supervisor's tick. Each input's
//! outcome is pushed onto a [`DeliveryLog`], and the next tick drains it into
//! [`Step`](crate::mesh_host::Step)s, so a delivery sits in the same stream as
//! the lease's own steps.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use mesh::{BlobRef, JobId};

/// Limits on one delivery. Owner settings, never constants in the courier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeliverySettings {
    /// How long one attempt against one peer may run. The store keeps the
    /// bytes a timed-out attempt already verified, so the next attempt asks
    /// only for what is missing: a short window costs a reconnect, not a
    /// restart.
    pub timeout: Duration,
    /// Extra attempts per peer after the first.
    pub retries: u32,
    /// Pause between attempts.
    pub retry_wait: Duration,
    /// How often a running fetch looks for an owner reclaim.
    pub cancel_poll: Duration,
}

impl Default for DeliverySettings {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(600),
            retries: 3,
            retry_wait: Duration::from_secs(2),
            cancel_poll: Duration::from_millis(250),
        }
    }
}

impl DeliverySettings {
    /// Refuse values that cannot form a timer.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.timeout.is_zero() || self.cancel_poll.is_zero() {
            return Err("delivery timeout and cancel poll must be greater than zero");
        }
        Ok(())
    }
}

/// How a courier fetch went, as the courier saw it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FetchReport {
    /// The carrier key of the peer that served the blob, when one did.
    pub served_by: Option<[u8; 32]>,
    /// Attempts made across all peers. Zero means no lane tried anything.
    pub attempts: u32,
    /// The last failure, kept for the record.
    pub last_error: Option<String>,
}

/// What became of one named input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeliveryOutcome {
    /// The device already held it.
    Held,
    /// Fetched and verified from the device at carrier key `from`.
    Delivered { from: [u8; 32], attempts: u32 },
    /// Nobody served it within the settings' attempts.
    Failed {
        attempts: u32,
        reason: Option<String>,
    },
    /// The owner reclaimed the device mid-fetch. Bytes already verified stay.
    Cancelled { attempts: u32 },
}

/// One input's delivery, tied to the job that asked for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Delivery {
    pub job: JobId,
    pub blob: BlobRef,
    pub outcome: DeliveryOutcome,
    pub elapsed_ms: u64,
}

/// Deliveries finished since the last tick. Shared between the supervisor and
/// the runs it spawns.
#[derive(Clone, Debug, Default)]
pub struct DeliveryLog(Arc<Mutex<Vec<Delivery>>>);

impl DeliveryLog {
    pub fn push(&self, delivery: Delivery) {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(delivery);
    }

    /// Take everything recorded so far, oldest first.
    pub fn drain(&self) -> Vec<Delivery> {
        std::mem::take(
            &mut *self
                .0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }
}

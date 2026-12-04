// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Delivering a job's inputs inside its run, with a record of each.

use std::time::{Duration, Instant};

use mesh::{BlobRef, JobControl, JobId, JobSpec, LeaseActivity};

use crate::mesh_host::courier::BlobCourier;
use crate::mesh_host::delivery::{Delivery, DeliveryLog, DeliveryOutcome};
use crate::mesh_host::host::BlobSpace;

/// Input names that carry a manifest: a JSON list of [`BlobRef`]s, each a
/// piece to deliver. A job holds at most 32 named inputs, far fewer than a
/// stage's weight pieces, so one manifest names any number of them.
pub const PIECES_INPUT: &str = "pieces";

/// Bring every input a job names onto this device, then say so.
///
/// Called **inside** the spawned run, after the lease is granted: fetching
/// before the grant spends bandwidth on races the device may lose. Transfer
/// time is therefore lease time, which is exactly why the run reports
/// [`LeaseActivity::Fetching`] while it happens — a downloading device and a
/// stalled one must not look the same to the ring.
///
/// Progress is whole blobs: bytes of finished inputs against all the bytes
/// the inputs name. The transport reports no bytes inside one fetch. Each
/// input's outcome lands on `log`; the next tick turns it into a step. An
/// owner reclaim stops the fetch at the next `cancel_poll`.
pub async fn deliver_inputs(
    job: JobId,
    spec: &JobSpec,
    blobs: &dyn BlobSpace,
    courier: &dyn BlobCourier,
    from: &[[u8; 32]],
    control: &JobControl,
    log: &DeliveryLog,
    cancel_poll: Duration,
) {
    control.set_activity(LeaseActivity::Fetching);
    let mut queue: Vec<BlobRef> = spec.inputs.iter().map(|i| i.blob.clone()).collect();
    let manifests: Vec<BlobRef> = spec
        .inputs
        .iter()
        .filter(|i| i.name.starts_with(PIECES_INPUT))
        .map(|i| i.blob.clone())
        .collect();
    let (mut done, mut total) = (0u64, queue.iter().map(|b| b.byte_len).sum::<u64>());
    let mut index = 0;
    while index < queue.len() {
        let blob = queue[index].clone();
        index += 1;
        let started = Instant::now();
        let ok = if courier.holds(&blob).await {
            record(log, job, &blob, DeliveryOutcome::Held, started);
            true
        } else {
            fetch_one(job, &blob, courier, from, control, log, cancel_poll, started).await
        };
        if !ok && control.is_cancelled() {
            return;
        }
        done += blob.byte_len;
        control.report(done, total);
        if ok && manifests.contains(&blob) {
            for piece in manifest_pieces(blobs, &blob).await {
                total += piece.byte_len;
                queue.push(piece);
            }
        }
    }
    control.set_activity(LeaseActivity::Preparing);
}

fn record(log: &DeliveryLog, job: JobId, blob: &BlobRef, outcome: DeliveryOutcome, at: Instant) {
    log.push(Delivery {
        job,
        blob: blob.clone(),
        outcome,
        elapsed_ms: at.elapsed().as_millis() as u64,
    });
}

#[allow(clippy::too_many_arguments)]
async fn fetch_one(
    job: JobId,
    blob: &BlobRef,
    courier: &dyn BlobCourier,
    from: &[[u8; 32]],
    control: &JobControl,
    log: &DeliveryLog,
    cancel_poll: Duration,
    started: Instant,
) -> bool {
    let cancelled = async {
        while !control.is_cancelled() {
            tokio::time::sleep(cancel_poll).await;
        }
    };
    let result = tokio::select! {
        biased;
        _ = cancelled => None,
        found = courier.fetch_reported(blob, from) => Some(found),
    };
    // A failure here is deliberately not fatal: `run_job` will fail on the
    // missing input with the error that says so precisely.
    match result {
        None => {
            record(log, job, blob, DeliveryOutcome::Cancelled { attempts: 0 }, started);
            false
        },
        Some(Ok(report)) if report.served_by.is_some() => {
            let from = report.served_by.unwrap_or_default();
            let attempts = report.attempts;
            record(log, job, blob, DeliveryOutcome::Delivered { from, attempts }, started);
            true
        },
        // No lane, nothing tried: nothing to record.
        Some(Ok(report)) if report.attempts == 0 => false,
        Some(Ok(report)) => {
            let outcome = DeliveryOutcome::Failed {
                attempts: report.attempts,
                reason: report.last_error,
            };
            record(log, job, blob, outcome, started);
            false
        },
        Some(Err(err)) => {
            let outcome = DeliveryOutcome::Failed {
                attempts: 0,
                reason: Some(err.to_string()),
            };
            record(log, job, blob, outcome, started);
            false
        },
    }
}

/// The pieces a delivered manifest names. A manifest that cannot be read is
/// treated as naming nothing; the stage then fails on its missing piece.
async fn manifest_pieces(blobs: &dyn BlobSpace, manifest: &BlobRef) -> Vec<BlobRef> {
    match blobs.as_source().fetch(manifest).await {
        Ok(Some(bytes)) => serde_json::from_slice(&bytes).unwrap_or_default(),
        _ => Vec::new(),
    }
}


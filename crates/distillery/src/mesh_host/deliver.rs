use std::time::{Duration, Instant};

use mesh::{BlobRef, JobControl, JobId, JobSpec, LeaseActivity};

use crate::mesh_host::courier::BlobCourier;
use crate::mesh_host::delivery::{Delivery, DeliveryLog, DeliveryOutcome};
use crate::mesh_host::host::BlobSpace;

pub const PIECES_INPUT: &str = "pieces";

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
    let mut done = 0u64;
    let mut total = queue.iter().fold(0u64, |sum, b| sum.saturating_add(b.byte_len));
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
        done = done.saturating_add(blob.byte_len);
        control.report(done, total);
        if ok && manifests.contains(&blob) {
            match manifest_pieces(blobs, &blob).await {
                Ok(pieces) => {
                    for piece in pieces {
                        total = total.saturating_add(piece.byte_len);
                        queue.push(piece);
                    }
                },
                Err(reason) => {
                    let outcome = DeliveryOutcome::Failed { attempts: 0, reason: Some(reason) };
                    record(log, job, &blob, outcome, started);
                },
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

async fn manifest_pieces(
    blobs: &dyn BlobSpace,
    manifest: &BlobRef,
) -> Result<Vec<BlobRef>, String> {
    let bytes = blobs
        .as_source()
        .fetch(manifest)
        .await
        .map_err(|err| format!("the piece manifest cannot be read: {err}"))?
        .ok_or("the piece manifest is missing")?;
    serde_json::from_slice(&bytes)
        .map_err(|err| format!("the piece manifest is not a list of blobs: {err}"))
}


use std::time::Duration;

use distillery::mesh_host::{
    BlobCourier, CourierError, DeliveryLog, DeliveryOutcome, PIECES_INPUT, deliver_inputs,
};
use mesh::namespace::BoxFuture;
use mesh::spec::{DeterminismClass, JobInput, JobSpec};
use mesh::{BlobRef, BlobSink, JobControl, JobId, MemoryBlobSpace, ResourceId};

struct HoldsAll;

impl BlobCourier for HoldsAll {
    fn fetch<'a>(
        &'a self,
        _: &'a BlobRef,
        _: &'a [[u8; 32]],
    ) -> BoxFuture<'a, Result<bool, CourierError>> {
        Box::pin(async { Ok(false) })
    }

    fn holds<'a>(&'a self, _: &'a BlobRef) -> BoxFuture<'a, bool> {
        Box::pin(async { true })
    }
}

async fn outcomes(blobs: &MemoryBlobSpace, manifest: BlobRef) -> Vec<(BlobRef, DeliveryOutcome)> {
    let payload = blobs.commit(b"payload").await.unwrap();
    let mut spec = JobSpec::simple(
        ResourceId::parse("mesh.blake3/v1").unwrap(),
        "payload",
        payload,
        "result",
        32,
        DeterminismClass::Exact,
    );
    spec.inputs.push(JobInput {
        name: PIECES_INPUT.into(),
        blob: manifest,
    });
    let log = DeliveryLog::default();
    let (_handle, control) = JobControl::new();
    let job = JobId([7; 32]);
    let poll = Duration::from_millis(10);
    deliver_inputs(job, &spec, blobs, &HoldsAll, &[], &control, &log, poll).await;
    log.drain()
        .into_iter()
        .skip(1)
        .map(|delivery| (delivery.blob, delivery.outcome))
        .collect()
}

fn only_a_failure_after_held(seen: &[(BlobRef, DeliveryOutcome)], manifest: &BlobRef) -> String {
    let [(held, DeliveryOutcome::Held), (failed, DeliveryOutcome::Failed { attempts: 0, reason })] = seen
    else {
        panic!("expected the manifest held, then failed: {seen:?}");
    };
    assert_eq!((held, failed), (manifest, manifest));
    reason.clone().expect("a reason")
}

#[tokio::test]
async fn an_unreadable_piece_manifest_is_a_failed_delivery() {
    let blobs = MemoryBlobSpace::in_memory();
    let manifest = blobs.commit(b"not a list of blobs").await.unwrap();
    let seen = outcomes(&blobs, manifest.clone()).await;
    let reason = only_a_failure_after_held(&seen, &manifest);
    assert!(reason.contains("piece manifest"), "{reason}");
}

#[tokio::test]
async fn a_piece_manifest_the_store_does_not_have_is_a_failed_delivery() {
    let blobs = MemoryBlobSpace::in_memory();
    let manifest = BlobRef::blake3(b"never stored");
    let seen = outcomes(&blobs, manifest.clone()).await;
    let reason = only_a_failure_after_held(&seen, &manifest);
    assert!(reason.contains("piece manifest"), "{reason}");
}

#[tokio::test]
async fn pieces_whose_sizes_overflow_are_still_delivered() {
    let blobs = MemoryBlobSpace::in_memory();
    let pieces = [b"one", b"two"].map(|bytes| BlobRef {
        byte_len: u64::MAX,
        ..BlobRef::blake3(bytes)
    });
    let bytes = serde_json::to_vec(&pieces).unwrap();
    let manifest = blobs.commit(&bytes).await.unwrap();
    let seen = outcomes(&blobs, manifest.clone()).await;
    let held: Vec<_> = seen
        .iter()
        .filter(|(_, outcome)| *outcome == DeliveryOutcome::Held)
        .map(|(blob, _)| blob.clone())
        .collect();
    assert_eq!(held, [manifest, pieces[0].clone(), pieces[1].clone()]);
    assert_eq!(seen.len(), held.len());
}

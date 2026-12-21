use mesh::{
    JobBoard, JobControlHandle, JobId, JobOutput, LeaseId, LeasePhase, LeasePolicy, NamespaceError,
    ReclaimReason, ReleaseReason, ResourceError, RunError,
};
use tokio::task::JoinHandle;

pub enum RunOutcome {
    Committed(Box<JobOutput>),
    Inline(Vec<u8>),
}

pub struct Reclaiming {
    pub reason: ReclaimReason,
    pub hard_cancel_at_ms: u64,
    pub signalled: bool,
}

pub struct InFlight {
    pub handle: JobControlHandle,
    pub task: JoinHandle<Result<RunOutcome, RunError>>,
    pub lease: Option<LeaseId>,
    pub reclaim: Option<Reclaiming>,
}

impl InFlight {
    pub fn is_reclaiming(&self) -> bool {
        self.reclaim.is_some()
    }
}

pub fn still_held(
    board: &JobBoard,
    job: JobId,
    lease: LeaseId,
    me: &[u8; 32],
    at_ms: u64,
    policy: &LeasePolicy,
) -> bool {
    board.job(job).is_some_and(|record| {
        matches!(
            record.lease_at(at_ms, policy),
            LeasePhase::Held { lease: held, holder, .. } if held == lease && &holder == me
        )
    })
}

pub fn release_reason(error: &RunError) -> ReleaseReason {
    match error {
        RunError::Namespace(NamespaceError::MissingBlob(_))
        | RunError::Resource(ResourceError::Namespace(NamespaceError::MissingBlob(_))) => {
            ReleaseReason::InputUnavailable
        },
        _ => ReleaseReason::Failed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use personae::{Ed25519Keypair, IdentityProvider, InMemoryProvider};
    use mesh::spec::{DeterminismClass, JobSpec};
    use mesh::{LeaseTerms, MeshEvent, MeshExt, ResourceId, to_operation};
    use p2panda_core::Operation;

    const MESH: [u8; 32] = [0x4d; 32];
    const EXACT: LeasePolicy = LeasePolicy { max_skew_ms: 0 };

    struct Device {
        keypair: Ed25519Keypair,
        seq: u32,
        backlink: Option<[u8; 32]>,
    }

    impl Device {
        fn new(seed: u8) -> Self {
            Self {
                keypair: InMemoryProvider::from_seed([seed; 32])
                    .derive_keypair(b"mesh-host")
                    .unwrap(),
                seq: 0,
                backlink: None,
            }
        }

        fn me(&self) -> [u8; 32] {
            self.keypair.public_key().to_bytes()
        }

        fn author(&mut self, event: &MeshEvent) -> Operation<MeshExt> {
            let op = to_operation(
                &mesh::MeshAuthor::in_process(&self.keypair),
                MESH,
                event,
                self.seq,
                self.backlink,
            )
            .unwrap();
            self.seq += 1;
            self.backlink = Some(*op.hash.as_bytes());
            op
        }
    }

    #[test]
    fn a_grant_that_lost_the_race_is_no_longer_held() {
        let mut asker = Device::new(1);
        let mut a = Device::new(2);
        let mut b = Device::new(3);

        let spec = JobSpec::simple(
            ResourceId::parse("mesh.delayed/v1").unwrap(),
            "payload",
            proofs::BlobRef::blake3(b"seed"),
            "result",
            64,
            DeterminismClass::Exact,
        )
        .leased(LeaseTerms::new(600_000, 60_000));
        let post = asker.author(&MeshEvent::JobPostedV2 {
            spec: Box::new(spec),
            nonce: 0,
            at_ms: 0,
        });
        let job = JobId(*post.hash.as_bytes());

        let mut grants = Vec::new();
        for device in [&mut a, &mut b] {
            grants.push(device.author(&MeshEvent::JobClaimed {
                job: job.0,
                at_ms: 1_000,
            }));
            grants.push(device.author(&MeshEvent::LeaseGranted {
                job: job.0,
                epoch: 0,
                granted_at_ms: 2_000,
                expires_at_ms: 602_000,
            }));
        }
        let (a_lease, b_lease) = (
            LeaseId(*grants[1].hash.as_bytes()),
            LeaseId(*grants[3].hash.as_bytes()),
        );

        let alone_a = JobBoard::fold(MESH, [&post, &grants[0], &grants[1]]);
        assert!(still_held(&alone_a, job, a_lease, &a.me(), 3_000, &EXACT));
        let alone_b = JobBoard::fold(MESH, [&post, &grants[2], &grants[3]]);
        assert!(still_held(&alone_b, job, b_lease, &b.me(), 3_000, &EXACT));

        let full = JobBoard::fold(
            MESH,
            [&post, &grants[0], &grants[1], &grants[2], &grants[3]],
        );
        let a_survives = still_held(&full, job, a_lease, &a.me(), 3_000, &EXACT);
        let b_survives = still_held(&full, job, b_lease, &b.me(), 3_000, &EXACT);
        assert!(
            a_survives ^ b_survives,
            "exactly one of two racing grants survives the fold"
        );
    }

    #[test]
    fn an_expired_lease_is_no_longer_held_and_an_unknown_job_never_was() {
        let mut asker = Device::new(1);
        let mut holder = Device::new(2);
        let spec = JobSpec::simple(
            ResourceId::parse("mesh.delayed/v1").unwrap(),
            "payload",
            proofs::BlobRef::blake3(b"seed"),
            "result",
            64,
            DeterminismClass::Exact,
        )
        .leased(LeaseTerms::new(60_000, 10_000));
        let post = asker.author(&MeshEvent::JobPostedV2 {
            spec: Box::new(spec),
            nonce: 0,
            at_ms: 0,
        });
        let job = JobId(*post.hash.as_bytes());
        let claim = holder.author(&MeshEvent::JobClaimed {
            job: job.0,
            at_ms: 1_000,
        });
        let grant = holder.author(&MeshEvent::LeaseGranted {
            job: job.0,
            epoch: 0,
            granted_at_ms: 2_000,
            expires_at_ms: 62_000,
        });
        let lease = LeaseId(*grant.hash.as_bytes());
        let board = JobBoard::fold(MESH, [&post, &claim, &grant]);

        assert!(still_held(&board, job, lease, &holder.me(), 3_000, &EXACT));
        assert!(
            !still_held(&board, job, lease, &holder.me(), 62_000, &EXACT),
            "the signed window closed"
        );
        assert!(
            !still_held(&board, job, lease, &Device::new(9).me(), 3_000, &EXACT),
            "someone else's lease is not this device's to run under"
        );
        assert!(
            !still_held(&board, JobId([7; 32]), lease, &holder.me(), 3_000, &EXACT),
            "a job this device has never heard of is not held"
        );
    }

    #[test]
    fn a_missing_blob_is_not_worker_unreliability() {
        let missing = RunError::Namespace(NamespaceError::MissingBlob("texts".to_string()));
        assert_eq!(release_reason(&missing), ReleaseReason::InputUnavailable);

        let broken = RunError::Namespace(NamespaceError::DigestMismatch("texts".to_string()));
        assert_eq!(release_reason(&broken), ReleaseReason::Failed);
    }

    #[test]
    fn a_missing_blob_a_resource_reports_is_not_worker_unreliability() {
        let missing = RunError::Resource(ResourceError::Namespace(NamespaceError::MissingBlob(
            "stage".to_string(),
        )));
        assert_eq!(release_reason(&missing), ReleaseReason::InputUnavailable);

        let broken = RunError::Resource(ResourceError::Backend("stage".to_string()));
        assert_eq!(release_reason(&broken), ReleaseReason::Failed);
    }
}

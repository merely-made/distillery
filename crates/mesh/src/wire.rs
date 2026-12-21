use p2panda_core::cbor::{decode_cbor_strict, encode_cbor};
use p2panda_core::operation::validate_operation;
use p2panda_core::prune::PruneFlag;
use p2panda_core::{Body, Hash, Header, Operation};
use serde::{Deserialize, Serialize};
use stickleback::{NamesPersona, SigningRefusal, sign_elsewhere};

use insigne::DerivedKeyAttestation;

use crate::author::MeshAuthor;
use crate::lease::{LeaseProgress, ReclaimReason, ReleaseReason};
use crate::retention::RetentionCheckpoint;
use crate::spec::{JobOutput, JobSpec};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MeshLogId {
    Events,
    Checkpoints,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshExt {
    pub mesh_id: [u8; 32],
    #[serde(
        rename = "p",
        skip_serializing_if = "PruneFlag::is_not_set",
        default = "PruneFlag::default"
    )]
    pub prune_flag: PruneFlag,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persona: Option<[u8; 32]>,
}

impl NamesPersona for MeshExt {
    fn persona_key(&self) -> Option<[u8; 32]> {
        self.persona
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum JobKind {
    Echo,
    Blake3,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeshEvent {
    JobPosted {
        kind: JobKind,
        payload: Vec<u8>,
        nonce: u64,
        at_ms: u64,
    },
    JobClaimed { job: [u8; 32], at_ms: u64 },
    JobDone {
        job: [u8; 32],
        result: Vec<u8>,
        at_ms: u64,
    },
    JobPostedV2 {
        spec: Box<JobSpec>,
        nonce: u64,
        at_ms: u64,
    },
    JobDoneV2 {
        job: [u8; 32],
        output: Box<JobOutput>,
        at_ms: u64,
    },
    LeaseGranted {
        job: [u8; 32],
        epoch: u32,
        granted_at_ms: u64,
        expires_at_ms: u64,
    },
    LeaseHeartbeat {
        job: [u8; 32],
        lease: [u8; 32],
        progress: LeaseProgress,
        at_ms: u64,
    },
    LeaseReleased {
        job: [u8; 32],
        lease: [u8; 32],
        reason: ReleaseReason,
        at_ms: u64,
    },
    LeaseRevokedByOwner {
        job: [u8; 32],
        lease: [u8; 32],
        reason: ReclaimReason,
        at_ms: u64,
    },
    JobCompletedUnderLease {
        job: [u8; 32],
        lease: [u8; 32],
        output: Box<JobOutput>,
        at_ms: u64,
    },
    DeviceAttested {
        attestation: Box<DerivedKeyAttestation>,
    },
    DevicePresented {
        persona_document: String,
        device_document: String,
    },
    RetentionCheckpoint {
        checkpoint: Box<RetentionCheckpoint>,
    },
    HistoryPruned { checkpoint: [u8; 32], at_ms: u64 },
}

impl MeshEvent {
    pub(crate) fn log_id(&self) -> MeshLogId {
        match self {
            Self::RetentionCheckpoint { .. } => MeshLogId::Checkpoints,
            _ => MeshLogId::Events,
        }
    }
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum WireError {
    #[error("mesh operation has no body")]
    MissingBody,
    #[error("mesh operation body is not a MeshEvent")]
    Malformed,
}

pub fn to_operation(
    author: &MeshAuthor,
    mesh_id: [u8; 32],
    event: &MeshEvent,
    seq_num: u32,
    backlink: Option<[u8; 32]>,
) -> Result<Operation<MeshExt>, SigningRefusal> {
    to_operation_with_prune(author, mesh_id, event, seq_num, backlink, false)
}

pub fn to_prune_operation(
    author: &MeshAuthor,
    mesh_id: [u8; 32],
    checkpoint: [u8; 32],
    at_ms: u64,
    seq_num: u32,
    backlink: Option<[u8; 32]>,
) -> Result<Operation<MeshExt>, SigningRefusal> {
    to_operation_with_prune(
        author,
        mesh_id,
        &MeshEvent::HistoryPruned { checkpoint, at_ms },
        seq_num,
        backlink,
        true,
    )
}

fn to_operation_with_prune(
    author: &MeshAuthor,
    mesh_id: [u8; 32],
    event: &MeshEvent,
    seq_num: u32,
    backlink: Option<[u8; 32]>,
    prune: bool,
) -> Result<Operation<MeshExt>, SigningRefusal> {
    let body_bytes = encode_cbor(event).expect("a MeshEvent always CBOR-encodes");
    let body = Body::from_bytes(&body_bytes);
    let builder = Header::builder()
        .body(&body_bytes)
        .seq_num(seq_num)
        .backlink(backlink.map(Hash::from));
    let extensions = MeshExt {
        mesh_id,
        prune_flag: PruneFlag::new(prune),
        persona: author.persona(),
    };
    let header = sign_elsewhere(builder, extensions, author.public_key(), author.signer())?;
    let hash = header.hash();
    Ok(Operation {
        hash,
        header,
        body: Some(body),
    })
}

pub fn from_operation(op: &Operation<MeshExt>) -> Result<([u8; 32], MeshEvent), WireError> {
    let body = op.body.as_ref().ok_or(WireError::MissingBody)?;
    let event: MeshEvent =
        decode_cbor_strict(body.to_bytes().as_slice()).map_err(|_| WireError::Malformed)?;
    Ok((op.header.extensions.mesh_id, event))
}

pub fn verify(operation: &Operation<MeshExt>) -> bool {
    validate_operation(operation).is_ok() && operation.hash == operation.header.hash()
}

#[cfg(test)]
pub(crate) mod in_process {
    use identity::Ed25519Keypair;
    use p2panda_core::Operation;

    use super::{MeshEvent, MeshExt};
    use crate::author::MeshAuthor;

    pub(crate) fn to_operation(
        keypair: &Ed25519Keypair,
        mesh_id: [u8; 32],
        event: &MeshEvent,
        seq_num: u32,
        backlink: Option<[u8; 32]>,
    ) -> Operation<MeshExt> {
        let author = MeshAuthor::in_process(keypair);
        super::to_operation(&author, mesh_id, event, seq_num, backlink).unwrap()
    }

    pub(crate) fn to_prune_operation(
        keypair: &Ed25519Keypair,
        mesh_id: [u8; 32],
        checkpoint: [u8; 32],
        at_ms: u64,
        seq_num: u32,
        backlink: Option<[u8; 32]>,
    ) -> Operation<MeshExt> {
        let author = MeshAuthor::in_process(keypair);
        super::to_prune_operation(&author, mesh_id, checkpoint, at_ms, seq_num, backlink)
            .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use identity::{Ed25519Keypair, IdentityProvider, InMemoryProvider};
    use p2panda_core::SigningKey;
    use p2panda_core::cbor::decode_cbor;
    use serde::{Deserialize, Serialize};

    const MESH: [u8; 32] = [0x4d; 32];

    fn keypair(seed: u8) -> Ed25519Keypair {
        InMemoryProvider::from_seed([seed; 32])
            .derive_keypair(b"mesh-wire")
            .unwrap()
    }

    fn author(seed: u8) -> MeshAuthor {
        MeshAuthor::in_process(&keypair(seed))
    }

    fn posted() -> MeshEvent {
        MeshEvent::JobPosted {
            kind: JobKind::Blake3,
            payload: b"hello mesh".to_vec(),
            nonce: 1,
            at_ms: 42,
        }
    }

    #[test]
    fn event_round_trips_through_an_operation() {
        let kp = author(7);
        let event = posted();
        let op = to_operation(&kp, MESH, &event, 0, None).unwrap();
        let (mesh_id, decoded) = from_operation(&op).expect("decode");
        assert_eq!(mesh_id, MESH);
        assert_eq!(decoded, event);
    }

    #[test]
    fn a_signed_operation_verifies() {
        let kp = author(7);
        let op = to_operation(&kp, MESH, &posted(), 0, None).unwrap();
        assert!(verify(&op));
    }

    #[test]
    fn tampering_the_mesh_id_breaks_verification() {
        let kp = author(7);
        let op = to_operation(&kp, MESH, &posted(), 0, None).unwrap();
        let elsewhere = to_operation(&kp, [0xff; 32], &posted(), 0, None).unwrap();
        assert_ne!(op.header.encode(), elsewhere.header.encode());
        let mut replayed = op.header.encode();
        *replayed.last_mut().unwrap() ^= 0xff;
        assert!(
            Header::<MeshExt>::decode(&replayed).is_err(),
            "the mesh id is signed, so a cross-mesh replay fails"
        );
    }

    #[test]
    fn the_per_author_log_validates_under_p2panda() {
        use p2panda_core::operation::{validate_backlink, validate_header};
        let kp = author(7);
        let op0 = to_operation(&kp, MESH, &posted(), 0, None).unwrap();
        let claim = MeshEvent::JobClaimed {
            job: *op0.hash.as_bytes(),
            at_ms: 50,
        };
        let op1 = to_operation(&kp, MESH, &claim, 1, Some(*op0.hash.as_bytes())).unwrap();

        assert!(validate_header(&op0.header).is_ok());
        assert!(validate_header(&op1.header).is_ok());
        assert!(validate_backlink(&op0.header, &op1.header).is_ok());
    }

    #[test]
    fn default_prune_flag_preserves_legacy_mesh_header_identity() {
        #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
        struct LegacyMeshExt {
            mesh_id: [u8; 32],
        }

        let held = keypair(7);
        let kp = author(7);
        let signing_key = SigningKey::from_bytes(&held.to_seed());
        let event = posted();
        let body = Body::from_bytes(&encode_cbor(&event).unwrap());
        let legacy = Header::builder()
            .body(body.as_bytes())
            .seq_num(0)
            .backlink(None)
            .build(&signing_key, LegacyMeshExt { mesh_id: MESH });
        let current = to_operation(&kp, MESH, &event, 0, None).unwrap();

        assert_eq!(legacy.encode(), current.header.encode());
        assert_eq!(legacy.hash(), current.header.hash());
        assert_eq!(legacy.signature, current.header.signature);
    }

    #[test]
    fn an_operation_naming_no_persona_keeps_its_legacy_bytes() {
        let op = to_operation(&author(7), MESH, &posted(), 0, None).unwrap();
        assert_eq!(
            op.hash.to_hex(),
            "fb8afd2715d2ab500724d8756ebcf8de58c5fb69934cbfda0e98779b1ce5225d"
        );
        assert_eq!(op.header.encode().len(), 214);
        assert_eq!(op.header.extensions.persona_key(), None);
    }

    #[test]
    fn an_operation_names_its_authors_persona_and_signs_it() {
        let key = keypair(7);
        let public = key.public_key().to_bytes();
        let named = MeshAuthor::elsewhere(public, [0x50; 32], move |bytes| {
            Ok(key.sign(bytes).to_bytes())
        });
        let op = to_operation(&named, MESH, &posted(), 0, None).unwrap();
        assert_eq!(op.header.extensions.persona_key(), Some([0x50; 32]));
        assert!(verify(&op));
        let decoded = Header::<MeshExt>::decode(&op.header.encode()).unwrap();
        assert_eq!(decoded.extensions.persona, Some([0x50; 32]));
        let legacy = to_operation(&author(7), MESH, &posted(), 0, None).unwrap();
        assert_ne!(op.hash, legacy.hash);

        let refused = MeshAuthor::elsewhere(public, [0x50; 32], |_| Err("locked".into()));
        assert_eq!(
            to_operation(&refused, MESH, &posted(), 0, None),
            Err(SigningRefusal::Refused("locked".into()))
        );
    }

    #[test]
    fn v2_events_survive_cbor_and_signed_operation_round_trips() {
        use crate::ident::{ImplementationId, ResourceId};
        use crate::spec::{DeterminismClass, JobOutput, VerificationClass};
        use proofs::BlobRef;

        let kp = author(7);
        let spec = JobSpec::simple(
            ResourceId::parse("esp.embed.lexical/v1").unwrap(),
            "texts",
            BlobRef::blake3(b"a batch"),
            "vectors",
            4096,
            DeterminismClass::Exact,
        );
        let post = MeshEvent::JobPostedV2 {
            spec: Box::new(spec.clone()),
            nonce: 3,
            at_ms: 11,
        };
        let post_op = to_operation(&kp, MESH, &post, 0, None).unwrap();
        assert_eq!(from_operation(&post_op).unwrap().1, post);
        assert!(verify(&post_op));

        let done = MeshEvent::JobDoneV2 {
            job: *post_op.hash.as_bytes(),
            output: Box::new(JobOutput {
                name: "vectors".to_string(),
                blob: BlobRef::blake3(b"the vectors"),
                resource: spec.resource.clone(),
                implementation: ImplementationId::parse("mesh.lexical.fnv1a/v1").unwrap(),
                verification: VerificationClass::ExactBytes,
            }),
            at_ms: 12,
        };
        let done_op = to_operation(&kp, MESH, &done, 1, Some(*post_op.hash.as_bytes())).unwrap();
        assert_eq!(from_operation(&done_op).unwrap().1, done);
        assert!(verify(&done_op));
    }

    #[test]
    fn adding_v2_variants_left_legacy_bytes_untouched() {
        #[derive(Serialize)]
        enum LegacyMeshEvent {
            JobPosted {
                kind: JobKind,
                payload: Vec<u8>,
                nonce: u64,
                at_ms: u64,
            },
        }

        let legacy_bytes = encode_cbor(&LegacyMeshEvent::JobPosted {
            kind: JobKind::Blake3,
            payload: b"hello mesh".to_vec(),
            nonce: 1,
            at_ms: 42,
        })
        .unwrap();
        assert_eq!(legacy_bytes, encode_cbor(&posted()).unwrap());
        let decoded: MeshEvent = decode_cbor(legacy_bytes.as_slice()).unwrap();
        assert_eq!(decoded, posted());
    }

    #[test]
    fn history_pruned_event_sets_the_upstream_flag() {
        let kp = author(7);
        let operation = to_prune_operation(&kp, MESH, [9; 32], 42, 3, Some([8; 32])).unwrap();
        assert!(operation.header.extensions.prune_flag.is_set());
        assert_eq!(
            from_operation(&operation).unwrap().1,
            MeshEvent::HistoryPruned {
                checkpoint: [9; 32],
                at_ms: 42
            }
        );
    }
}

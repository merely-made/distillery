use std::collections::BTreeSet;

use identity::{Ed25519PublicKey, Ed25519Signature};
use serde::{Deserialize, Serialize};

use crate::author::{MeshAuthor, SigningRefusal};
use crate::{JobBoard, JobId, LeaseId, LeasePhase, LeasePolicy, ResourceId};

pub const REMOTE_SESSION_CLAIM_VERSION: u8 = 1;

pub const MAX_REMOTE_SESSION_CREDENTIAL_BYTES: usize = 1_024;

const SIGNING_CONTEXT: &[u8] = b"mere/mesh/remote-session-claim/v1\0";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteSessionClaim {
    version: u8,
    mesh_id: [u8; 32],
    job: JobId,
    lease: LeaseId,
    epoch: u32,
    client: [u8; 32],
    server_peer: [u8; 32],
    device_index: u32,
    signature: Vec<u8>,
}

pub struct RemoteAdmission<'a> {
    pub mesh_id: [u8; 32],
    pub board: &'a JobBoard,
    pub server_author: [u8; 32],
    pub server_peer: [u8; 32],
    pub connected_peer: [u8; 32],
    pub requested_device: u32,
    pub offered_devices: &'a BTreeSet<u32>,
    pub expected_resource: &'a ResourceId,
    pub now_ms: u64,
    pub lease_policy: &'a LeasePolicy,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RemoteClaimError {
    #[error("remote-session credential exceeds {MAX_REMOTE_SESSION_CREDENTIAL_BYTES} bytes")]
    CredentialTooLarge,
    #[error("invalid remote-session credential: {0}")]
    Decode(String),
    #[error("unsupported remote-session claim version {0}")]
    UnsupportedVersion(u8),
    #[error("remote-session signature has the wrong length")]
    SignatureLength,
    #[error("remote-session signature is invalid")]
    Signature,
    #[error("remote-session claim belongs to another mesh")]
    WrongMesh,
    #[error("remote-session claim names another server")]
    WrongServer,
    #[error("remote-session server is not its author's known carrier")]
    UnattestedServer,
    #[error("remote-session claim names another device index")]
    WrongDevice,
    #[error("remote-session device index is not offered")]
    DeviceNotOffered,
    #[error("remote-session job is unknown")]
    UnknownJob,
    #[error("remote-session client did not post this job")]
    NotJobPoster,
    #[error("remote-session connection does not belong to the client")]
    WrongClientPeer,
    #[error("remote-session job names another resource")]
    WrongResource,
    #[error("remote-session lease is not live on this server")]
    LeaseNotHeld,
}

impl RemoteSessionClaim {
    #[allow(clippy::too_many_arguments)]
    pub fn signed(
        signer: &MeshAuthor,
        mesh_id: [u8; 32],
        job: JobId,
        lease: LeaseId,
        epoch: u32,
        server_peer: [u8; 32],
        device_index: u32,
    ) -> Result<Self, SigningRefusal> {
        let mut claim = Self {
            version: REMOTE_SESSION_CLAIM_VERSION,
            mesh_id,
            job,
            lease,
            epoch,
            client: signer.public_key(),
            server_peer,
            device_index,
            signature: Vec::new(),
        };
        claim.signature = signer.sign(&claim.signing_bytes())?.to_vec();
        Ok(claim)
    }

    pub fn encode(&self) -> Result<Vec<u8>, RemoteClaimError> {
        p2panda_core::cbor::encode_cbor(self)
            .map_err(|error| RemoteClaimError::Decode(error.to_string()))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, RemoteClaimError> {
        if bytes.len() > MAX_REMOTE_SESSION_CREDENTIAL_BYTES {
            return Err(RemoteClaimError::CredentialTooLarge);
        }
        p2panda_core::cbor::decode_cbor_strict(bytes)
            .map_err(|error| RemoteClaimError::Decode(error.to_string()))
    }

    pub fn job(&self) -> JobId {
        self.job
    }

    pub fn lease(&self) -> LeaseId {
        self.lease
    }

    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    pub fn client(&self) -> [u8; 32] {
        self.client
    }

    pub fn server_peer(&self) -> [u8; 32] {
        self.server_peer
    }

    pub fn device_index(&self) -> u32 {
        self.device_index
    }

    pub fn authorize(&self, admission: &RemoteAdmission<'_>) -> Result<(), RemoteClaimError> {
        self.verify_signature()?;
        if self.version != REMOTE_SESSION_CLAIM_VERSION {
            return Err(RemoteClaimError::UnsupportedVersion(self.version));
        }
        if self.mesh_id != admission.mesh_id {
            return Err(RemoteClaimError::WrongMesh);
        }
        if self.server_peer != admission.server_peer {
            return Err(RemoteClaimError::WrongServer);
        }
        let devices = admission.board.devices();
        if devices.carrier_of(&admission.server_author) != Some(admission.server_peer) {
            return Err(RemoteClaimError::UnattestedServer);
        }
        if self.device_index != admission.requested_device {
            return Err(RemoteClaimError::WrongDevice);
        }
        if !admission.offered_devices.contains(&self.device_index) {
            return Err(RemoteClaimError::DeviceNotOffered);
        }

        let job = admission
            .board
            .job(self.job)
            .ok_or(RemoteClaimError::UnknownJob)?;
        if job.posted_by != self.client {
            return Err(RemoteClaimError::NotJobPoster);
        }
        if devices.carrier_of(&self.client) != Some(admission.connected_peer) {
            return Err(RemoteClaimError::WrongClientPeer);
        }
        if job.spec.as_deref().map(|spec| &spec.resource) != Some(admission.expected_resource) {
            return Err(RemoteClaimError::WrongResource);
        }
        if !matches!(
            job.lease_at(admission.now_ms, admission.lease_policy),
            LeasePhase::Held {
                epoch,
                lease,
                holder,
                ..
            } if epoch == self.epoch
                && lease == self.lease
                && holder == admission.server_author
        ) {
            return Err(RemoteClaimError::LeaseNotHeld);
        }
        Ok(())
    }

    fn verify_signature(&self) -> Result<(), RemoteClaimError> {
        let bytes: [u8; 64] = self
            .signature
            .as_slice()
            .try_into()
            .map_err(|_| RemoteClaimError::SignatureLength)?;
        let key =
            Ed25519PublicKey::from_bytes(&self.client).map_err(|_| RemoteClaimError::Signature)?;
        let signature = Ed25519Signature::from_bytes(&bytes);
        if key.verify(&self.signing_bytes(), &signature) {
            Ok(())
        } else {
            Err(RemoteClaimError::Signature)
        }
    }

    fn signing_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(SIGNING_CONTEXT.len() + 32 * 5 + 1 + 4 + 4);
        bytes.extend_from_slice(SIGNING_CONTEXT);
        bytes.push(self.version);
        bytes.extend_from_slice(&self.mesh_id);
        bytes.extend_from_slice(&self.job.0);
        bytes.extend_from_slice(&self.lease.0);
        bytes.extend_from_slice(&self.epoch.to_le_bytes());
        bytes.extend_from_slice(&self.client);
        bytes.extend_from_slice(&self.server_peer);
        bytes.extend_from_slice(&self.device_index.to_le_bytes());
        bytes
    }
}

#[cfg(test)]
mod tests;

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Lease-bound authority for a remote compute session.
//!
//! Burn Remote treats its authorization bytes as opaque and asks its
//! application authorizer once, when a session opens. This module owns the
//! transport-neutral meaning of those bytes. It deliberately knows neither
//! Burn nor Iroh types: the adapter converts authenticated endpoint ids to the
//! same 32-byte public-key form the mesh directory records, then asks
//! [`RemoteSessionClaim::authorize`].
//!
//! Admission compares carrier keys: the key a transport authenticated must be
//! the carrier of the author the claim names ([`DeviceDirectory::carrier_of`]).
//! An attested author's carrier is its author key (vault lock plan, ruling
//! 92); a listed author's is the carrier key its device document gives
//! (persona document D53).
//!
//! [`DeviceDirectory::carrier_of`]: crate::DeviceDirectory::carrier_of

use std::collections::BTreeSet;

use identity::{Ed25519PublicKey, Ed25519Signature};
use serde::{Deserialize, Serialize};

use crate::author::{MeshAuthor, SigningRefusal};
use crate::{JobBoard, JobId, LeaseId, LeasePhase, LeasePolicy, ResourceId};

/// Current credential wire version.
pub const REMOTE_SESSION_CLAIM_VERSION: u8 = 1;

/// Largest opaque credential this decoder accepts.
///
/// The v1 credential is under 300 bytes. The wider ceiling leaves room for a
/// later field without letting an admission request allocate arbitrary input.
pub const MAX_REMOTE_SESSION_CREDENTIAL_BYTES: usize = 1_024;

const SIGNING_CONTEXT: &[u8] = b"mere/mesh/remote-session-claim/v1\0";

/// Signed authority presented by a job poster to the device holding its lease.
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

/// The live facts an admitting remote server must bind to the signed claim.
pub struct RemoteAdmission<'a> {
    /// Mesh whose board is being projected.
    pub mesh_id: [u8; 32],
    /// Current folded board.
    pub board: &'a JobBoard,
    /// This server's mesh author key.
    pub server_author: [u8; 32],
    /// This server's authenticated transport key: its carrier key.
    pub server_peer: [u8; 32],
    /// Authenticated transport key on the incoming connection: the client
    /// device's carrier key.
    pub connected_peer: [u8; 32],
    /// Device index requested from the remote protocol.
    pub requested_device: u32,
    /// Device indices this server has deliberately offered.
    pub offered_devices: &'a BTreeSet<u32>,
    /// Exact resource whose active lease may open this session.
    pub expected_resource: &'a ResourceId,
    /// Server clock reading used for the live lease projection.
    pub now_ms: u64,
    /// Server lease-time policy.
    pub lease_policy: &'a LeasePolicy,
}

/// Why a remote session claim was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RemoteClaimError {
    /// The opaque credential is too large to inspect safely.
    #[error("remote-session credential exceeds {MAX_REMOTE_SESSION_CREDENTIAL_BYTES} bytes")]
    CredentialTooLarge,
    /// The credential is not the canonical claim shape.
    #[error("invalid remote-session credential: {0}")]
    Decode(String),
    /// A claim from another wire generation cannot be interpreted here.
    #[error("unsupported remote-session claim version {0}")]
    UnsupportedVersion(u8),
    /// Signature bytes did not have the Ed25519 width.
    #[error("remote-session signature has the wrong length")]
    SignatureLength,
    /// The client key did not sign the complete claim.
    #[error("remote-session signature is invalid")]
    Signature,
    /// The claim belongs to another mesh.
    #[error("remote-session claim belongs to another mesh")]
    WrongMesh,
    /// The claim names another server transport identity.
    #[error("remote-session claim names another server")]
    WrongServer,
    /// This server's transport identity is not its mesh author's carrier.
    #[error("remote-session server is not its author's known carrier")]
    UnattestedServer,
    /// The requested device differs from the signed device.
    #[error("remote-session claim names another device index")]
    WrongDevice,
    /// The signed device is not offered by this server.
    #[error("remote-session device index is not offered")]
    DeviceNotOffered,
    /// No such job exists on the current board.
    #[error("remote-session job is unknown")]
    UnknownJob,
    /// The signer is a ring member, but not the author who posted this job.
    #[error("remote-session client did not post this job")]
    NotJobPoster,
    /// The connecting transport identity is not the signer's carrier.
    #[error("remote-session connection does not belong to the client")]
    WrongClientPeer,
    /// The job leases a different resource.
    #[error("remote-session job names another resource")]
    WrongResource,
    /// The job is not in the exact live lease named by the claim.
    #[error("remote-session lease is not live on this server")]
    LeaseNotHeld,
}

impl RemoteSessionClaim {
    /// Sign a claim as the job poster's mesh author.
    ///
    /// # Errors
    ///
    /// [`SigningRefusal`]: the author's signer made no signature that
    /// verifies; no claim exists.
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

    /// Encode for Burn Remote's opaque authorization field.
    pub fn encode(&self) -> Result<Vec<u8>, RemoteClaimError> {
        p2panda_core::cbor::encode_cbor(self)
            .map_err(|error| RemoteClaimError::Decode(error.to_string()))
    }

    /// Decode a bounded opaque authorization field.
    pub fn decode(bytes: &[u8]) -> Result<Self, RemoteClaimError> {
        if bytes.len() > MAX_REMOTE_SESSION_CREDENTIAL_BYTES {
            return Err(RemoteClaimError::CredentialTooLarge);
        }
        p2panda_core::cbor::decode_cbor_strict(bytes)
            .map_err(|error| RemoteClaimError::Decode(error.to_string()))
    }

    /// Job this session exercises.
    pub fn job(&self) -> JobId {
        self.job
    }

    /// Lease this session is bound to.
    pub fn lease(&self) -> LeaseId {
        self.lease
    }

    /// Lease epoch this session is bound to.
    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Mesh author that signed the claim.
    pub fn client(&self) -> [u8; 32] {
        self.client
    }

    /// Transport identity the claim may be presented to.
    pub fn server_peer(&self) -> [u8; 32] {
        self.server_peer
    }

    /// Offered compute-device index the claim selects.
    pub fn device_index(&self) -> u32 {
        self.device_index
    }

    /// Decide admission from the claim, authenticated connection, and current
    /// board projection.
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
        // The server answers on its author's carrier: the author key itself
        // when attested (ruling 92), the listed carrier key otherwise (D53).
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

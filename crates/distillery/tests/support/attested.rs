// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Fixture for the attested transport path. A retained signer cannot supply
//! a transport keypair. Simulate provisioning a single mesh key instead.

use insigne::DerivedKeyAttestation;
use mesh::MESH_AUTHOR_SALT;
use personae::{
    Ed25519Keypair, Ed25519PublicKey, IdentityError, IdentityProvider, InMemoryProvider,
};

/// Only this material crosses from the fixture issuer into the lane.
pub struct Release {
    master: Ed25519PublicKey,
    mesh_seed: [u8; 32],
    attestation: DerivedKeyAttestation,
}

impl Release {
    pub fn issue(seed: [u8; 32]) -> Self {
        let issuer = InMemoryProvider::from_seed(seed);
        Self {
            master: issuer.master_public_key(),
            mesh_seed: issuer.derive_keypair(MESH_AUTHOR_SALT).unwrap().to_seed(),
            attestation: issuer.attest_derived_key(MESH_AUTHOR_SALT).unwrap(),
        }
    }

    pub fn into_provider(self) -> impl IdentityProvider {
        let key = Ed25519Keypair::from_seed(self.mesh_seed);
        let checked = self.attestation.check(MESH_AUTHOR_SALT).unwrap();
        assert_eq!(checked.master(), &self.master.to_bytes());
        assert_eq!(checked.derived(), &key.public_key().to_bytes());
        MeshKey {
            master: self.master,
            key,
            attestation: self.attestation,
        }
    }
}

struct MeshKey {
    master: Ed25519PublicKey,
    key: Ed25519Keypair,
    attestation: DerivedKeyAttestation,
}

impl IdentityProvider for MeshKey {
    fn master_public_key(&self) -> Ed25519PublicKey {
        self.master
    }

    fn derive_keypair(&self, salt: &[u8]) -> Result<Ed25519Keypair, IdentityError> {
        (salt == MESH_AUTHOR_SALT)
            .then(|| self.key.clone())
            .ok_or(IdentityError::Locked)
    }

    fn attest_derived_key(&self, salt: &[u8]) -> Result<DerivedKeyAttestation, IdentityError> {
        (salt == MESH_AUTHOR_SALT)
            .then(|| self.attestation.clone())
            .ok_or(IdentityError::Locked)
    }
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! An in-process [`MeshCustody`] over fixed seeds and the mesh crate's
//! fixture documents, with a lock a test turns.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use distillery::mesh_custody::{CustodyError, MeshCustody, MeshDocuments};
use mesh::persona_fixtures::{ListedDevice, Seeds, key, public};
use personae::{
    DeviceAgreement, DeviceKeyProvider, DeviceKeypair, Ed25519Keypair, Ed25519PublicKey,
    Ed25519Signature, IdentityError, PersonaId,
};

/// A carrier key handed over as custody releases one, through the public
/// provider seam.
struct Released(Ed25519Keypair);

impl DeviceKeyProvider for Released {
    fn carrier_keypair(&self, _: PersonaId, _: &[u8]) -> Result<Ed25519Keypair, IdentityError> {
        Ok(self.0.clone())
    }
    fn agreement_key(&self, _: PersonaId, _: &[u8]) -> Result<DeviceAgreement, IdentityError> {
        Err(IdentityError::Locked)
    }
    fn author_public_key(&self, _: PersonaId, _: &[u8]) -> Result<Ed25519PublicKey, IdentityError> {
        Err(IdentityError::Locked)
    }
    fn author_sign(
        &self,
        _: PersonaId,
        _: &[u8],
        _: &[u8],
    ) -> Result<Ed25519Signature, IdentityError> {
        Err(IdentityError::Locked)
    }
}

/// One device's custody: its seeds, its documents, and a lock.
pub struct InProcessCustody {
    master: [u8; 32],
    author: Ed25519Keypair,
    carrier: Ed25519Keypair,
    documents: Mutex<MeshDocuments>,
    locked: AtomicBool,
    signing_off: AtomicBool,
    refused: AtomicUsize,
}

impl InProcessCustody {
    /// Custody for `device`, listed by the persona with master seed
    /// `master`, whose keys come from `seeds`.
    pub fn new(master: u8, seeds: Seeds, device: &ListedDevice) -> Self {
        Self {
            master: public(master),
            author: key(seeds.author),
            carrier: key(seeds.carrier),
            documents: Mutex::new(MeshDocuments {
                persona: device.persona_document.clone(),
                device: device.device_document.clone(),
            }),
            locked: AtomicBool::new(false),
            signing_off: AtomicBool::new(false),
            refused: AtomicUsize::new(0),
        }
    }

    pub fn lock(&self) {
        self.locked.store(true, Ordering::SeqCst);
    }

    pub fn unlock(&self) {
        self.locked.store(false, Ordering::SeqCst);
    }

    /// Refuse signatures while still releasing the carrier key, as a
    /// signing grant taken away does.
    pub fn refuse_signing(&self, refuse: bool) {
        self.signing_off.store(refuse, Ordering::SeqCst);
    }

    /// How many signatures were refused while locked.
    pub fn refused(&self) -> usize {
        self.refused.load(Ordering::SeqCst)
    }

    /// Replace the documents custody holds, as a newer persona document does.
    pub fn hold(&self, device: &ListedDevice) {
        *self.documents.lock().unwrap() = MeshDocuments {
            persona: device.persona_document.clone(),
            device: device.device_document.clone(),
        };
    }

    fn open(&self) -> Result<(), CustodyError> {
        match self.locked.load(Ordering::SeqCst) {
            true => Err(CustodyError::Locked),
            false => Ok(()),
        }
    }
}

impl MeshCustody for InProcessCustody {
    fn master_public_key(&self) -> [u8; 32] {
        self.master
    }

    fn carrier_keypair(&self) -> Result<DeviceKeypair, CustodyError> {
        self.open()?;
        Released(self.carrier.clone())
            .device_carrier(PersonaId::for_master(&self.master), b"mesh")
            .map_err(|e| CustodyError::Refused(e.to_string()))
    }

    fn author_public_key(&self) -> Result<[u8; 32], CustodyError> {
        Ok(self.author.public_key().to_bytes())
    }

    fn author_sign(&self, bytes: &[u8]) -> Result<[u8; 64], CustodyError> {
        if let Err(locked) = self.open() {
            self.refused.fetch_add(1, Ordering::SeqCst);
            return Err(locked);
        }
        if self.signing_off.load(Ordering::SeqCst) {
            return Err(CustodyError::Refused("signing is not granted".into()));
        }
        Ok(self.author.sign(bytes).to_bytes())
    }

    /// Readable while locked, as custody's documents are.
    fn documents(&self) -> Result<MeshDocuments, CustodyError> {
        Ok(self.documents.lock().unwrap().clone())
    }
}

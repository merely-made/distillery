// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! [`MeshCustody`] over the installed custodian (persona document D52):
//! the headless host calls it as app `distillery`, like every other app.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use castellan_client::custody::{CUSTODY_ROUTE, DeviceEntry};
use castellan_client::custody_client::CustodyClientError;
use castellan_client::custody_identity::CustodyIdentity;
use ostiary::declaration::{AppDeclaration, CustodyOperation, CustodyUse, NamePattern};
use personae::{DeviceKeyProvider, DeviceKeypair, IdentityError, IdentityProvider, PersonaId};

use super::{CustodyError, MESH_DEVICE_LABEL, MeshCustody, MeshDocuments, this_device_document};

/// The app name the host connects to the custodian as.
pub const CUSTODY_APP: &str = "distillery";

/// What the host declares: the custody route, status, the lock watch the
/// client keeps, and the device-key and document operations, for the one
/// device label [`MESH_DEVICE_LABEL`].
pub fn declaration() -> AppDeclaration {
    AppDeclaration {
        routes: vec![NamePattern::exact(CUSTODY_ROUTE)],
        custody: CustodyUse {
            operations: [
                CustodyOperation::Status,
                CustodyOperation::WatchLock,
                CustodyOperation::DeviceCarrierKey,
                CustodyOperation::DeviceAuthorKey,
                CustodyOperation::DeviceAuthorSign,
                CustodyOperation::Documents,
                CustodyOperation::PublishDeviceEntries,
            ]
            .into(),
            device_labels: vec![NamePattern::exact(MESH_DEVICE_LABEL)],
            ..CustodyUse::default()
        },
        ..AppDeclaration::default()
    }
}

/// This device's mesh keys and documents, asked of the custodian.
pub struct CustodianMesh {
    identity: Arc<CustodyIdentity>,
    device_name: Option<String>,
    published: AtomicBool,
}

impl CustodianMesh {
    /// Over a connected custody identity. `device_name` names this machine
    /// only if it has no device identity yet.
    pub fn new(identity: Arc<CustodyIdentity>, device_name: Option<String>) -> Self {
        Self {
            identity,
            device_name,
            published: AtomicBool::new(false),
        }
    }

    /// The custody identity underneath.
    pub fn identity(&self) -> &CustodyIdentity {
        &self.identity
    }

    fn persona(&self) -> PersonaId {
        PersonaId::for_master(&self.master_public_key())
    }

    fn label() -> &'static [u8] {
        MESH_DEVICE_LABEL.as_bytes()
    }
}

fn identity_error(error: IdentityError) -> CustodyError {
    match error {
        IdentityError::Locked => CustodyError::Locked,
        other => CustodyError::Refused(other.to_string()),
    }
}

fn client_error(error: CustodyClientError) -> CustodyError {
    if error.is_pending() {
        CustodyError::Locked
    } else {
        CustodyError::Refused(error.to_string())
    }
}

impl MeshCustody for CustodianMesh {
    fn master_public_key(&self) -> [u8; 32] {
        self.identity.master_public_key().to_bytes()
    }

    fn carrier_keypair(&self) -> Result<DeviceKeypair, CustodyError> {
        let keys = self.identity.device_keys(self.device_name.clone());
        keys.device_carrier(self.persona(), Self::label())
            .map_err(identity_error)
    }

    fn author_public_key(&self) -> Result<[u8; 32], CustodyError> {
        let keys = self.identity.device_keys(self.device_name.clone());
        keys.author_public_key(self.persona(), Self::label())
            .map(|key| key.to_bytes())
            .map_err(identity_error)
    }

    fn author_sign(&self, bytes: &[u8]) -> Result<[u8; 64], CustodyError> {
        let keys = self.identity.device_keys(self.device_name.clone());
        keys.author_sign(self.persona(), Self::label(), bytes)
            .map(|signature| signature.to_bytes())
            .map_err(identity_error)
    }

    /// Lists this device's `mesh` author and carrier keys (D34) until one
    /// publish succeeds, then reads the documents and picks this device's.
    fn documents(&self) -> Result<MeshDocuments, CustodyError> {
        let persona = self.persona().0;
        if !self.published.load(Ordering::SeqCst) {
            let entry = DeviceEntry {
                label: MESH_DEVICE_LABEL.into(),
                author: true,
                carrier: true,
                agree: false,
                services: Vec::new(),
            };
            self.identity
                .publish_device_entries(persona, self.device_name.clone(), vec![entry])
                .map_err(client_error)?;
            self.published.store(true, Ordering::SeqCst);
        }
        let held = self
            .identity
            .documents(Some(persona))
            .map_err(client_error)?;
        let text = held
            .persona
            .ok_or_else(|| CustodyError::Refused("custody holds no persona document".into()))?;
        let author = self.author_public_key()?;
        this_device_document(
            &self.master_public_key(),
            &author,
            &text,
            held.devices.iter().map(String::as_str),
        )
    }
}

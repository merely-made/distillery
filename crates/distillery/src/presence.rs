// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A listed host states its standing by presenting its documents (persona
//! document D53): at start, and again whenever custody's texts differ from
//! the ones it last presented. The same texts are what it offers at the
//! mesh's door (D57), kept in an [`OfferCell`] so the door never waits on
//! custody.

use std::sync::{Arc, PoisonError, RwLock};

use muniment::Backend;
use murm_sync::{Offered, Presented};

use crate::mesh_custody::{CustodyError, MeshCustody, MeshDocuments};
use crate::mesh_host::MeshHost;

/// Why nothing was presented.
#[derive(Debug, thiserror::Error)]
pub(crate) enum PresentError {
    /// Custody gave no documents.
    #[error(transparent)]
    Custody(#[from] CustodyError),
    /// The host could not author them.
    #[error("{0}")]
    Host(String),
}

/// The last documents custody gave, shared with the mesh's gate. Empty, it
/// offers an empty proof, which no gate admits.
#[derive(Clone, Debug, Default)]
pub(crate) struct OfferCell(Arc<RwLock<Option<MeshDocuments>>>);

impl OfferCell {
    /// Hold `documents`, if they differ from the ones held.
    pub(crate) fn hold(&self, documents: &MeshDocuments) {
        let mut held = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if held.as_ref() != Some(documents) {
            *held = Some(documents.clone());
        }
    }

    /// What the door offers now.
    pub(crate) fn offered(&self) -> Offered {
        match &*self.0.read().unwrap_or_else(PoisonError::into_inner) {
            Some(documents) => Offered::Documents(Presented {
                persona: documents.persona.clone(),
                device: documents.device.clone(),
            }),
            None => Offered::Proof(Vec::new()),
        }
    }
}

/// The custody a host presents from, what it last presented, and the cell
/// its door offers from.
pub(crate) struct Presence {
    custody: Arc<dyn MeshCustody>,
    last: Option<MeshDocuments>,
    offer: OfferCell,
}

impl Presence {
    pub(crate) fn new(custody: Arc<dyn MeshCustody>, offer: OfferCell) -> Self {
        Self {
            custody,
            last: None,
            offer,
        }
    }

    /// Present custody's documents if they differ from the last presented.
    /// Whether it presented; a failure leaves the last presented as it was,
    /// so the next call tries again. The door offers custody's newest texts
    /// even when presenting them failed.
    pub(crate) async fn refresh<B>(&mut self, host: &MeshHost<B>) -> Result<bool, PresentError>
    where
        B: Backend + Clone + Send + Sync + 'static,
    {
        let custody = self.custody.clone();
        let documents = tokio::task::spawn_blocking(move || custody.documents())
            .await
            .map_err(|error| PresentError::Host(error.to_string()))??;
        self.offer.hold(&documents);
        if self.last.as_ref() == Some(&documents) {
            return Ok(false);
        }
        host.present(documents.persona.clone(), documents.device.clone())
            .await
            .map_err(|error| PresentError::Host(error.to_string()))?;
        self.last = Some(documents);
        Ok(true)
    }
}

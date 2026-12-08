// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A listed host states its standing by presenting its documents (persona
//! document D53): at start, and again whenever custody's texts differ from
//! the ones it last presented.

use std::sync::Arc;

use muniment::Backend;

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

/// The custody a host presents from, and what it last presented.
pub(crate) struct Presence {
    custody: Arc<dyn MeshCustody>,
    last: Option<MeshDocuments>,
}

impl Presence {
    pub(crate) fn new(custody: Arc<dyn MeshCustody>) -> Self {
        Self {
            custody,
            last: None,
        }
    }

    /// Present custody's documents if they differ from the last presented.
    /// Whether it presented; a failure leaves the last presented as it was,
    /// so the next call tries again.
    pub(crate) async fn refresh<B>(&mut self, host: &MeshHost<B>) -> Result<bool, PresentError>
    where
        B: Backend + Clone + Send + Sync + 'static,
    {
        let custody = self.custody.clone();
        let documents = tokio::task::spawn_blocking(move || custody.documents())
            .await
            .map_err(|error| PresentError::Host(error.to_string()))??;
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

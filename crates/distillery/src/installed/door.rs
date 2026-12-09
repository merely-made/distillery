// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What an installed host offers at its mesh's door (persona document D57,
//! D66): a host in custody its current documents, from a cell presence
//! keeps fresh; an attested host its attestation, as a proof.

use std::sync::Arc;
use std::time::Duration;

use mesh::{Accepted, MESH_AUTHOR_SALT, attestation_proof, mesh_gate};
use murm_sync::DocumentGate;

use super::{InstalledAuthority, InstalledError, Keys};
use crate::mesh_custody::blocking;
use crate::presence::OfferCell;

impl InstalledAuthority {
    /// The mesh's gate over the opener's rule, with this device's own
    /// persona always accepted (D65), and the cell a host in custody offers
    /// from. Asks custody for its documents once; the door never does.
    /// `redial_ceiling` bounds this host's wait after a door refuses it (D71).
    pub(super) fn door(
        &self,
        accepted: &Accepted,
        redial_ceiling: Duration,
    ) -> Result<(Arc<DocumentGate>, Option<OfferCell>), InstalledError> {
        accepted.keep(self.master_public_key());
        let (gate, cell) = match &self.keys {
            Keys::Derived(identity) => {
                let proof = attestation_proof(&identity.attest_derived_key(MESH_AUTHOR_SALT)?);
                (mesh_gate(accepted, move || proof.clone()), None)
            },
            Keys::Custody(custody) => {
                let cell = OfferCell::default();
                cell.hold(&blocking(|| custody.documents())?);
                let offered = cell.clone();
                (mesh_gate(accepted, move || offered.offered()), Some(cell))
            },
        };
        Ok((Arc::new(gate.with_redial_ceiling(redial_ceiling)), cell))
    }
}

use std::sync::Arc;
use std::time::Duration;

use mesh::{Accepted, MESH_AUTHOR_SALT, attestation_proof, mesh_gate};
use murm_sync::DocumentGate;

use super::{InstalledAuthority, InstalledError, Keys};
use crate::mesh_custody::blocking;
use crate::presence::OfferCell;

impl InstalledAuthority {
    pub(super) fn door(
        &self,
        accepted: &Accepted,
        redial_ceiling: Duration,
    ) -> Result<(Arc<DocumentGate>, Option<OfferCell>), InstalledError> {
        accepted.keep(self.master_public_key());
        let (gate, cell) = match &self.keys {
            Keys::Derived(identity) => {
                accepted.keep(identity.master_public_key().to_bytes());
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

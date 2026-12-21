use std::collections::BTreeSet;
use std::sync::{Arc, PoisonError, RwLock};

use identity::AttestationKeys;
use insigne::DerivedKeyAttestation;
use murm_sync::{DocumentGate, Offered};
use p2panda_core::Operation;
use p2panda_core::cbor::{decode_cbor_strict, encode_cbor};

use crate::board::JobBoard;
use crate::directory::attests;
use crate::wire::{MeshEvent, MeshExt, from_operation};

pub const MAX_PROOF_BYTES: usize = 4096;

#[derive(Clone, Debug, Default)]
pub struct Accepted {
    masters: Arc<RwLock<Masters>>,
}

#[derive(Debug, Default)]
struct Masters {
    listed: BTreeSet<[u8; 32]>,
    kept: BTreeSet<[u8; 32]>,
}

impl Accepted {
    pub fn new(masters: impl IntoIterator<Item = [u8; 32]>) -> Self {
        let accepted = Self::default();
        accepted.replace(masters);
        accepted
    }

    pub fn keep(&self, master: [u8; 32]) {
        self.write(|masters| {
            masters.kept.insert(master);
        });
    }

    pub fn accepts(&self, master: &[u8; 32]) -> bool {
        let masters = self.masters.read().unwrap_or_else(PoisonError::into_inner);
        masters.listed.contains(master) || masters.kept.contains(master)
    }

    pub fn replace(&self, masters: impl IntoIterator<Item = [u8; 32]>) {
        let listed = masters.into_iter().collect();
        self.write(|masters| masters.listed = listed);
    }

    pub fn masters(&self) -> BTreeSet<[u8; 32]> {
        let masters = self.masters.read().unwrap_or_else(PoisonError::into_inner);
        masters.listed.union(&masters.kept).copied().collect()
    }

    fn write(&self, change: impl FnOnce(&mut Masters)) {
        change(&mut self.masters.write().unwrap_or_else(PoisonError::into_inner));
    }
}

pub fn attestation_proof(attestation: &DerivedKeyAttestation) -> Offered {
    Offered::Proof(encode_cbor(attestation).unwrap_or_default())
}

pub fn proof_attestation(bytes: &[u8]) -> Option<DerivedKeyAttestation> {
    if bytes.len() > MAX_PROOF_BYTES {
        return None;
    }
    decode_cbor_strict(bytes).ok()
}

pub fn proof_admits(accepted: &Accepted, peer: [u8; 32], bytes: &[u8]) -> bool {
    proof_attestation(bytes).is_some_and(|attestation| {
        attests(peer, &attestation)
            && attestation
                .master_public_key()
                .is_ok_and(|master| accepted.accepts(&master.to_bytes()))
    })
}

pub fn mesh_gate(
    accepted: &Accepted,
    offer: impl Fn() -> Offered + Send + Sync + 'static,
) -> DocumentGate {
    let (rule, proof) = (accepted.clone(), accepted.clone());
    let accepts = move |id: &murm_sync::Uuid, master: &[u8; 32]| {
        *id == insigne::persona_uuid(master) && rule.accepts(master)
    };
    DocumentGate::new(murm_sync::Directory::new(), accepts, offer)
        .with_proof(move |peer, bytes| proof_admits(&proof, peer.to_bytes(), bytes))
}

pub fn feed(gate: &DocumentGate, operation: &Operation<MeshExt>) -> bool {
    let Ok((
        _,
        MeshEvent::DevicePresented {
            persona_document,
            device_document,
        },
    )) = from_operation(operation)
    else {
        return false;
    };
    let persona = gate.take_persona(&persona_document).unwrap_or(false);
    let device = gate.take_device(&device_document).unwrap_or(false);
    persona || device
}

pub fn feed_board(gate: &DocumentGate, board: &JobBoard) -> bool {
    let held = board.devices().documents();
    let personas: Vec<_> = held.personas().collect();
    let mut newer = false;
    for id in &personas {
        if let Some(text) = held.persona_text(id) {
            newer |= gate.take_persona(text).unwrap_or(false);
        }
    }
    for id in &personas {
        for text in held.device_texts(id) {
            newer |= gate.take_device(text).unwrap_or(false);
        }
    }
    newer
}

#[cfg(test)]
mod tests;

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Who a mesh admits at the door (persona document D57, D58, D66, D67).
//!
//! Whoever opens a mesh says which personas it accepts, as an [`Accepted`]
//! set of master keys. [`mesh_gate`] builds Murm's [`DocumentGate`] over it:
//! a listed device is admitted when its documents verify and an accepted
//! persona lists the session's carrier key; an attested device (admitted
//! until P5, D58) offers its [`DerivedKeyAttestation`] as a proof, admitted
//! when it attests the session's peer key under an accepted master (D66).
//!
//! The gate's directory learns newer documents from the board
//! ([`feed`], [`feed_board`]); the mesh judges its sessions again when one
//! was newer (D67).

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

/// The most bytes a proof may be. An attestation is a few hundred.
pub const MAX_PROOF_BYTES: usize = 4096;

/// The persona master keys a mesh's opener accepts. Clones share one set,
/// which may change while the mesh is joined; run
/// [`SyncedMesh::rejudge`](crate::SyncedMesh::rejudge) after a change.
#[derive(Clone, Debug, Default)]
pub struct Accepted {
    masters: Arc<RwLock<Masters>>,
}

#[derive(Debug, Default)]
struct Masters {
    /// The set the opener gave, replaced whole.
    listed: BTreeSet<[u8; 32]>,
    /// Keys every replacement keeps: the opener's own persona.
    kept: BTreeSet<[u8; 32]>,
}

impl Accepted {
    /// Accept `masters`.
    pub fn new(masters: impl IntoIterator<Item = [u8; 32]>) -> Self {
        let accepted = Self::default();
        accepted.replace(masters);
        accepted
    }

    /// Accept `master` always: [`replace`](Self::replace) keeps it.
    pub fn keep(&self, master: [u8; 32]) {
        self.write(|masters| {
            masters.kept.insert(master);
        });
    }

    /// Whether `master` is accepted.
    pub fn accepts(&self, master: &[u8; 32]) -> bool {
        let masters = self.masters.read().unwrap_or_else(PoisonError::into_inner);
        masters.listed.contains(master) || masters.kept.contains(master)
    }

    /// Replace the set, keeping the kept keys.
    pub fn replace(&self, masters: impl IntoIterator<Item = [u8; 32]>) {
        let listed = masters.into_iter().collect();
        self.write(|masters| masters.listed = listed);
    }

    /// Every accepted master key, kept ones included.
    pub fn masters(&self) -> BTreeSet<[u8; 32]> {
        let masters = self.masters.read().unwrap_or_else(PoisonError::into_inner);
        masters.listed.union(&masters.kept).copied().collect()
    }

    fn write(&self, change: impl FnOnce(&mut Masters)) {
        change(&mut self.masters.write().unwrap_or_else(PoisonError::into_inner));
    }
}

/// An attestation as a door proof: the CBOR the board carries it in.
pub fn attestation_proof(attestation: &DerivedKeyAttestation) -> Offered {
    Offered::Proof(encode_cbor(attestation).unwrap_or_default())
}

/// The attestation a proof carries, if it is one: bounded by
/// [`MAX_PROOF_BYTES`] and strictly decoded.
pub fn proof_attestation(bytes: &[u8]) -> Option<DerivedKeyAttestation> {
    if bytes.len() > MAX_PROOF_BYTES {
        return None;
    }
    decode_cbor_strict(bytes).ok()
}

/// Whether a proof admits the session peer `peer`: an attestation of that
/// key, signed by its master under the mesh author salt, and the master
/// accepted.
pub fn proof_admits(accepted: &Accepted, peer: [u8; 32], bytes: &[u8]) -> bool {
    proof_attestation(bytes).is_some_and(|attestation| {
        attests(peer, &attestation)
            && attestation
                .master_public_key()
                .is_ok_and(|master| accepted.accepts(&master.to_bytes()))
    })
}

/// The mesh's gate: personas by `accepted` master key, attestations as
/// proofs, and this end's offer from `offer`, asked at each door.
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

/// Feed the gate a presenting operation's documents. Whether either was
/// newer than the one held.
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

/// Feed the gate every document the board holds: each persona's, then its
/// devices'. Whether any was newer.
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

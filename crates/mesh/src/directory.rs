// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Which persona is behind a mesh author key.
//!
//! A mesh operation is signed by a key *derived* from a persona master key
//! (salt [`MESH_AUTHOR_SALT`]). Since the vault lock plan's ruling 92 that same
//! author key is the device's transport identity, so a peer is addressed by
//! its author directly and the master never reaches a transport. What the
//! board alone cannot say is which persona an author acts for, and which
//! authors are attested devices at all: that is this directory.
//!
//! *Before ruling 92* transports addressed the master, and this directory was
//! how an author was resolved to an address.
//!
//! The binding already existed. [`personae`](identity) mints a
//! [`DerivedKeyAttestation`]: a statement, signed *by the master*, that this
//! derived key belongs to it. Publishing one on the mesh turns the board into
//! a directory, and it is self-authenticating — no new record format, no
//! trusted third party, nothing to get wrong.
//!
//! Two rules make it safe, and both are checked before the fact is stored:
//!
//! - the master's signature must verify over the mesh-author salt; and
//! - the attested derived key must be the **operation's own author**, so a
//!   device can only ever attest itself. Without that second rule anyone could
//!   publish a true attestation about somebody else and point the ring's blob
//!   fetches at a device of their choosing.
//!
//! *Since persona document D53* a device may instead be listed in its
//! persona's signed documents: the persona document lists the device, and
//! the device's own document lists its author key and, under the same label,
//! its carrier key, the key a transport binds. A device presents both
//! documents on the board ([`MeshEvent::DevicePresented`]), and its
//! operations' headers name the persona's master key. An attested device is
//! addressed by its author key; a listed one by its carrier key.
//!
//! [`MeshEvent::DevicePresented`]: crate::MeshEvent::DevicePresented

use identity::AttestationKeys;
use std::collections::{BTreeMap, BTreeSet};

use insigne::DerivedKeyAttestation;
use insigne::document::Role;
use insigne::document::directory::{Directory, Listed};
use serde::{Deserialize, Serialize};
use stickleback::{ListedWriter, listed_writer};

/// The derivation salt a mesh authoring key is minted under. A host that signs
/// mesh operations with a key derived under any other salt cannot be found by
/// its peers.
pub const MESH_AUTHOR_SALT: &[u8] = b"mesh-author";

/// Which persona is behind each mesh author: attested authors by their
/// master's attestation, listed authors by their persona's documents.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(from = "Stored", into = "Stored")]
pub struct DeviceDirectory {
    /// Attested author key → the master key that attested it.
    devices: BTreeMap<[u8; 32], [u8; 32]>,
    /// Author key → every persona master key its operations' headers name.
    named: BTreeMap<[u8; 32], BTreeSet<[u8; 32]>>,
    /// The persona and device documents devices presented.
    listed: Directory,
}

impl DeviceDirectory {
    /// Whether no device is known either way.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// How many authors are known, attested or listed.
    pub fn len(&self) -> usize {
        let listed = self.named.keys().filter(|author| {
            !self.devices.contains_key(*author) && self.listed_author(author).is_some()
        });
        self.devices.len() + listed.count()
    }

    /// The master key behind a mesh author: its attestation's, or the persona
    /// that lists it.
    pub fn master_of(&self, author: &[u8; 32]) -> Option<[u8; 32]> {
        if let Some(master) = self.devices.get(author) {
            return Some(*master);
        }
        self.listed_author(author).map(|listed| *listed.master())
    }

    /// Whether `author` is an attested device.
    pub fn is_attested(&self, author: &[u8; 32]) -> bool {
        self.devices.contains_key(author)
    }

    /// Whether `author` is listed in the documents of the persona its
    /// operations name.
    pub fn is_listed(&self, author: &[u8; 32]) -> bool {
        self.listed_author(author).is_some()
    }

    /// Whether `author` is a known device, attested or listed.
    pub fn is_known(&self, author: &[u8; 32]) -> bool {
        self.is_attested(author) || self.is_listed(author)
    }

    /// The key a transport authenticates for `author`: an attested author's
    /// own key (vault lock plan, ruling 92), or the carrier key a listed
    /// author's device document gives under the same label.
    pub fn carrier_of(&self, author: &[u8; 32]) -> Option<[u8; 32]> {
        if self.devices.contains_key(author) {
            return Some(*author);
        }
        let listed = self.listed_author(author)?;
        listed.key(Role::Carrier).copied()
    }

    /// The author behind a carrier key: the attested author that is the key
    /// itself, or the listed author under the same label. A carrier two
    /// personas list answers nobody (D46).
    pub fn author_of_carrier(&self, carrier: &[u8; 32]) -> Option<[u8; 32]> {
        if self.devices.contains_key(carrier) {
            return Some(*carrier);
        }
        let listed = self.listed.carrier(carrier).ok()?;
        let author = *listed.key(Role::Author)?;
        (self.carrier_of(&author) == Some(*carrier)).then_some(author)
    }

    /// Every attested device, in author order.
    pub fn entries(&self) -> impl Iterator<Item = (&[u8; 32], &[u8; 32])> {
        self.devices.iter()
    }

    /// Every listed device's author and persona master key, in author order.
    pub fn listed_entries(&self) -> impl Iterator<Item = ([u8; 32], [u8; 32])> + '_ {
        self.named.keys().filter_map(|author| {
            let listed = self.listed_author(author)?;
            Some((*author, *listed.master()))
        })
    }

    /// The verified persona and device documents devices presented.
    pub fn documents(&self) -> &Directory {
        &self.listed
    }

    /// The one place the persona its operations name lists `author`. An
    /// author whose operations name more than one persona resolves to none.
    fn listed_author(&self, author: &[u8; 32]) -> Option<Listed<'_>> {
        let mut named = self.named.get(author)?.iter();
        let master = named.next()?;
        if named.next().is_some() {
            return None;
        }
        let persona = insigne::persona_uuid(master);
        self.listed.author_of(&persona, author).ok()
    }

    /// Record a self-attestation. Rejected unless it verifies and the attested
    /// derived key is `author`.
    pub(crate) fn admit(&mut self, author: [u8; 32], attestation: &DerivedKeyAttestation) -> bool {
        if !attests(author, attestation) {
            return false;
        }
        let Ok(master) = attestation.master_public_key() else {
            return false;
        };
        self.devices.insert(author, master.to_bytes());
        true
    }

    /// Whether an operation by `author` has named the persona `master`.
    pub(crate) fn names(&self, author: &[u8; 32], master: &[u8; 32]) -> bool {
        self.named
            .get(author)
            .is_some_and(|named| named.contains(master))
    }

    /// Record that an operation by `author` names the persona `master`.
    pub(crate) fn name(&mut self, author: [u8; 32], master: [u8; 32]) {
        self.named.entry(author).or_default().insert(master);
    }

    /// Take presented documents: every persona document, then every device
    /// document, each in text order, so the result does not depend on the
    /// order operations arrived in. A document that does not verify, or a
    /// device whose persona is not held, is left out.
    pub(crate) fn take_presented(&mut self, personas: BTreeSet<String>, devices: BTreeSet<String>) {
        for text in &personas {
            let _ = self.listed.take_persona(text);
        }
        for text in &devices {
            let _ = self.listed.take_device(text);
        }
    }

    fn texts(&self) -> (BTreeSet<String>, BTreeSet<String>) {
        let personas: Vec<_> = self.listed.personas().collect();
        let persona_texts = personas
            .iter()
            .filter_map(|id| self.listed.persona_text(id))
            .map(str::to_owned)
            .collect();
        let device_texts = personas
            .iter()
            .flat_map(|id| self.listed.device_texts(id))
            .map(str::to_owned)
            .collect();
        (persona_texts, device_texts)
    }
}

impl PartialEq for DeviceDirectory {
    fn eq(&self, other: &Self) -> bool {
        self.devices == other.devices && self.named == other.named && self.texts() == other.texts()
    }
}

impl Eq for DeviceDirectory {}

/// The serialized form: the attested map as before, and the listed half as
/// the signed texts, left out while empty so an attested-only directory keeps
/// its bytes.
#[derive(Clone, Serialize, Deserialize)]
struct Stored {
    devices: BTreeMap<[u8; 32], [u8; 32]>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    named: BTreeMap<[u8; 32], BTreeSet<[u8; 32]>>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    persona_documents: BTreeSet<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    device_documents: BTreeSet<String>,
}

impl From<Stored> for DeviceDirectory {
    fn from(stored: Stored) -> Self {
        let mut directory = Self {
            devices: stored.devices,
            named: stored.named,
            listed: Directory::new(),
        };
        directory.take_presented(stored.persona_documents, stored.device_documents);
        directory
    }
}

impl From<DeviceDirectory> for Stored {
    fn from(directory: DeviceDirectory) -> Self {
        let (persona_documents, device_documents) = directory.texts();
        Self {
            devices: directory.devices,
            named: directory.named,
            persona_documents,
            device_documents,
        }
    }
}

/// Why presented documents were refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PresentationFault {
    /// The operation's header names no persona.
    #[error("the presenting operation names no persona")]
    Unnamed,
    /// A document does not verify, or the device document does not stand
    /// under the persona document.
    #[error("the presented documents do not verify")]
    Unverified,
    /// The persona document is not the one the header names.
    #[error("the presented persona is not the one the operation names")]
    OtherPersona,
    /// The device document does not list the operation's author as an
    /// author key, or lists it more than once.
    #[error("the presented device document does not list the author")]
    AuthorUnlisted,
}

impl PresentationFault {
    /// Stable refusal code for the store's admission.
    pub fn code(self) -> &'static str {
        match self {
            Self::Unnamed => "device-documents-unnamed",
            Self::Unverified => "invalid-device-documents",
            Self::OtherPersona => "device-documents-other-persona",
            Self::AuthorUnlisted => "device-documents-unlisted-author",
        }
    }
}

/// Whether `author`'s operation, whose header names `named`, presents a
/// persona document and a device document that verify, are that persona's,
/// and list `author` as an author key.
///
/// Public because the store checks it before a mutation, and the fold checks
/// it again on the way in, as [`attests`].
///
/// # Errors
///
/// [`PresentationFault`].
pub fn presents(
    author: [u8; 32],
    named: Option<[u8; 32]>,
    persona_document: &str,
    device_document: &str,
) -> Result<ListedWriter, PresentationFault> {
    let named = named.ok_or(PresentationFault::Unnamed)?;
    let mut directory = Directory::new();
    directory
        .take_persona(persona_document)
        .map_err(|_| PresentationFault::Unverified)?;
    if directory
        .persona(&insigne::persona_uuid(&named))
        .is_none()
    {
        return Err(PresentationFault::OtherPersona);
    }
    directory
        .take_device(device_document)
        .map_err(|_| PresentationFault::Unverified)?;
    listed_writer(&directory, &named, &author).map_err(|_| PresentationFault::AuthorUnlisted)
}

/// Whether `attestation` is `author`'s own, and genuinely signed by its master.
///
/// Public because the store checks it before a mutation, and the fold checks it
/// again on the way in — one rule, two doors.
pub fn attests(author: [u8; 32], attestation: &DerivedKeyAttestation) -> bool {
    attestation.check(MESH_AUTHOR_SALT).is_ok_and(|checked| {
        checked
            .attestation()
            .derived_public_key()
            .is_ok_and(|derived| derived.to_bytes() == author)
    })
}

#[cfg(test)]
mod listed_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use identity::{IdentityProvider, InMemoryProvider};

    fn device(seed: u8) -> (InMemoryProvider, [u8; 32], DerivedKeyAttestation) {
        let provider = InMemoryProvider::from_seed([seed; 32]);
        let author = provider
            .derive_keypair(MESH_AUTHOR_SALT)
            .unwrap()
            .public_key()
            .to_bytes();
        let attestation = provider.attest_derived_key(MESH_AUTHOR_SALT).unwrap();
        (provider, author, attestation)
    }

    #[test]
    fn a_self_attestation_resolves_the_author_to_its_master() {
        let (provider, author, attestation) = device(1);
        let mut directory = DeviceDirectory::default();
        assert!(directory.admit(author, &attestation));
        assert_eq!(
            directory.master_of(&author),
            Some(provider.master_public_key().to_bytes()),
            "the mesh author resolves to the key a transport addresses"
        );
        assert_ne!(
            directory.master_of(&author),
            Some(author),
            "the derived key and the master key are genuinely different"
        );
    }

    #[test]
    fn a_device_may_only_attest_itself() {
        let (_, alice, alice_attestation) = device(1);
        let (_, bob, _) = device(2);
        let mut directory = DeviceDirectory::default();

        // Alice's attestation is perfectly valid — and still refused when Bob
        // publishes it, because it does not attest Bob. Otherwise anyone could
        // point the ring's fetches at a device of their choosing.
        assert!(!directory.admit(bob, &alice_attestation));
        assert!(directory.is_empty());
        assert!(directory.admit(alice, &alice_attestation));
    }

    #[test]
    fn an_attestation_for_another_salt_does_not_count() {
        let provider = InMemoryProvider::from_seed([3; 32]);
        let author = provider
            .derive_keypair(b"mesh-author")
            .unwrap()
            .public_key()
            .to_bytes();
        let other = provider.attest_derived_key(b"some-other-protocol").unwrap();
        assert!(
            !attests(author, &other),
            "a key minted for another protocol is not this device's mesh identity"
        );
    }

    #[test]
    fn a_tampered_attestation_is_refused() {
        let (_, author, attestation) = device(4);
        let mut forged: DerivedKeyAttestation = p2panda_core::cbor::decode_cbor(
            p2panda_core::cbor::encode_cbor(&attestation)
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        assert!(attests(author, &forged), "the round trip is faithful");

        // Swap in another master and the signature no longer covers it.
        let (_, _, other) = device(5);
        forged = p2panda_core::cbor::decode_cbor(
            p2panda_core::cbor::encode_cbor(&other).unwrap().as_slice(),
        )
        .unwrap();
        assert!(!attests(author, &forged));
    }

    #[test]
    fn a_checkpoint_keeps_the_devices_it_was_taken_with() {
        let (provider, author, attestation) = device(4);
        let mut directory = DeviceDirectory::default();
        assert!(directory.admit(author, &attestation));
        let snapshot = crate::retention::JobBoardSnapshot {
            jobs: Vec::new(),
            devices: Some(directory),
        };
        let board = crate::board::JobBoard::fold_from_snapshot([0x4d; 32], &snapshot, []);
        assert_eq!(
            board.devices().master_of(&author),
            Some(provider.master_public_key().to_bytes())
        );
    }
}

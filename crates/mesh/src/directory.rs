use identity::AttestationKeys;
use std::collections::{BTreeMap, BTreeSet};

use insigne::DerivedKeyAttestation;
use insigne::document::Role;
use insigne::document::directory::{Directory, Listed};
use serde::{Deserialize, Serialize};
use stickleback::{ListedWriter, listed_writer};

pub const MESH_AUTHOR_SALT: &[u8] = b"mesh-author";

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(from = "Stored", into = "Stored")]
pub struct DeviceDirectory {
    devices: BTreeMap<[u8; 32], [u8; 32]>,
    named: BTreeMap<[u8; 32], BTreeSet<[u8; 32]>>,
    listed: Directory,
}

impl DeviceDirectory {
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn len(&self) -> usize {
        let listed = self.named.keys().filter(|author| {
            !self.devices.contains_key(*author) && self.listed_author(author).is_some()
        });
        self.devices.len() + listed.count()
    }

    pub fn master_of(&self, author: &[u8; 32]) -> Option<[u8; 32]> {
        if let Some(master) = self.devices.get(author) {
            return Some(*master);
        }
        self.listed_author(author).map(|listed| *listed.master())
    }

    pub fn is_attested(&self, author: &[u8; 32]) -> bool {
        self.devices.contains_key(author)
    }

    pub fn is_listed(&self, author: &[u8; 32]) -> bool {
        self.listed_author(author).is_some()
    }

    pub fn is_known(&self, author: &[u8; 32]) -> bool {
        self.is_attested(author) || self.is_listed(author)
    }

    pub fn carrier_of(&self, author: &[u8; 32]) -> Option<[u8; 32]> {
        if self.devices.contains_key(author) {
            return Some(*author);
        }
        let listed = self.listed_author(author)?;
        listed.key(Role::Carrier).copied()
    }

    pub fn author_of_carrier(&self, carrier: &[u8; 32]) -> Option<[u8; 32]> {
        if self.devices.contains_key(carrier) {
            return Some(*carrier);
        }
        let listed = self.listed.carrier(carrier).ok()?;
        let author = *listed.key(Role::Author)?;
        (self.carrier_of(&author) == Some(*carrier)).then_some(author)
    }

    pub fn entries(&self) -> impl Iterator<Item = (&[u8; 32], &[u8; 32])> {
        self.devices.iter()
    }

    pub fn listed_entries(&self) -> impl Iterator<Item = ([u8; 32], [u8; 32])> + '_ {
        self.named.keys().filter_map(|author| {
            let listed = self.listed_author(author)?;
            Some((*author, *listed.master()))
        })
    }

    pub fn documents(&self) -> &Directory {
        &self.listed
    }

    fn listed_author(&self, author: &[u8; 32]) -> Option<Listed<'_>> {
        let mut named = self.named.get(author)?.iter();
        let master = named.next()?;
        if named.next().is_some() {
            return None;
        }
        let persona = insigne::persona_uuid(master);
        self.listed.author_of(&persona, author).ok()
    }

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

    pub(crate) fn names(&self, author: &[u8; 32], master: &[u8; 32]) -> bool {
        self.named
            .get(author)
            .is_some_and(|named| named.contains(master))
    }

    pub(crate) fn name(&mut self, author: [u8; 32], master: [u8; 32]) {
        self.named.entry(author).or_default().insert(master);
    }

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

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PresentationFault {
    #[error("the presenting operation names no persona")]
    Unnamed,
    #[error("the presented documents do not verify")]
    Unverified,
    #[error("the presented persona is not the one the operation names")]
    OtherPersona,
    #[error("the presented device document does not list the author")]
    AuthorUnlisted,
}

impl PresentationFault {
    pub fn code(self) -> &'static str {
        match self {
            Self::Unnamed => "device-documents-unnamed",
            Self::Unverified => "invalid-device-documents",
            Self::OtherPersona => "device-documents-other-persona",
            Self::AuthorUnlisted => "device-documents-unlisted-author",
        }
    }
}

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

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What a mesh host takes from custody (persona document D3, D4, D52).
//!
//! A listed device has its own author key, which signs inside custody and
//! never leaves it, and its own carrier key, which custody releases for the
//! transport to bind. [`MeshCustody`] is that seam: the persona's master
//! key, this device's carrier keypair, its author key and signatures by it,
//! and the documents that list them. The installed custodian answers it
//! with the `custodian` feature ([`CustodianMesh`]); tests answer it in
//! process.

use std::sync::Arc;

use insigne::document::Role;
use insigne::document::device::DeviceDocument;
use insigne::document::persona::PersonaDocument;
use mesh::MeshAuthor;
use personae::DeviceKeypair;

#[cfg(feature = "custodian")]
mod custodian;
#[cfg(feature = "custodian")]
pub use custodian::{CUSTODY_APP, CustodianMesh, declaration};

/// The device-key label a mesh host's author and carrier keys sit under.
pub const MESH_DEVICE_LABEL: &str = "mesh";

/// Why custody gave no answer.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CustodyError {
    /// Custody is locked; it answers again at unlock.
    #[error("custody is locked")]
    Locked,
    /// Anything else custody or the route refused, in its words.
    #[error("custody: {0}")]
    Refused(String),
}

/// The two signed texts a listed device presents: its persona's document
/// and its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshDocuments {
    /// The persona document, as signed.
    pub persona: String,
    /// This device's document, as signed.
    pub device: String,
}

/// What a mesh host takes from custody, for one persona and this device,
/// under [`MESH_DEVICE_LABEL`]. Every call may block its thread.
pub trait MeshCustody: Send + Sync {
    /// The persona's master public key.
    fn master_public_key(&self) -> [u8; 32];

    /// This device's carrier keypair, for the transport to bind.
    ///
    /// # Errors
    ///
    /// [`CustodyError`]: locked, not granted, or the route failed.
    fn carrier_keypair(&self) -> Result<DeviceKeypair, CustodyError>;

    /// This device's author public key.
    ///
    /// # Errors
    ///
    /// As [`Self::carrier_keypair`].
    fn author_public_key(&self) -> Result<[u8; 32], CustodyError>;

    /// A signature over `bytes` by this device's author key, made in custody.
    ///
    /// # Errors
    ///
    /// As [`Self::carrier_keypair`]; while locked, [`CustodyError::Locked`].
    fn author_sign(&self, bytes: &[u8]) -> Result<[u8; 64], CustodyError>;

    /// The persona document and this device's document, as signed.
    ///
    /// # Errors
    ///
    /// As [`Self::carrier_keypair`], or no held document lists this device.
    fn documents(&self) -> Result<MeshDocuments, CustodyError>;
}

/// The mesh author whose signatures are asked of `custody` and whose
/// operations name its persona.
///
/// # Errors
///
/// What custody refused when asked for the author key.
pub fn custody_author(custody: Arc<dyn MeshCustody>) -> Result<MeshAuthor, CustodyError> {
    let public = blocking(|| custody.author_public_key())?;
    let persona = custody.master_public_key();
    Ok(MeshAuthor::elsewhere(public, persona, move |bytes| {
        blocking(|| custody.author_sign(bytes)).map_err(|error| error.to_string())
    }))
}

/// Of a persona's signed documents, the device document that lists
/// `author` under [`MESH_DEVICE_LABEL`], each checked with insigne.
///
/// # Errors
///
/// [`CustodyError::Refused`]: the persona document does not verify or is
/// another persona's, or not exactly one device document lists `author`.
pub fn this_device_document<'a>(
    master: &[u8; 32],
    author: &[u8; 32],
    persona: &str,
    devices: impl IntoIterator<Item = &'a str>,
) -> Result<MeshDocuments, CustodyError> {
    let refused = |m: &str| CustodyError::Refused(m.into());
    let listing = PersonaDocument::parse_signed(persona)
        .map_err(|e| CustodyError::Refused(format!("persona document: {e}")))?;
    if listing.document().controller() != master {
        return Err(refused("the persona document is another persona's"));
    }
    let mut found = devices.into_iter().filter(|text| {
        DeviceDocument::parse_signed(listing.document(), text).is_ok_and(|device| {
            device.document().keys(Role::Author).get(MESH_DEVICE_LABEL) == Some(author)
        })
    });
    let device = found
        .next()
        .ok_or_else(|| refused("no device document lists this device's mesh author key"))?;
    if found.next().is_some() {
        return Err(refused("two device documents list this device's mesh author key"));
    }
    Ok(MeshDocuments {
        persona: persona.to_owned(),
        device: device.to_owned(),
    })
}

/// Run a call that blocks its thread from async code: on a thread of its
/// own inside a runtime, which every flavour and a `LocalSet` allow; inline
/// outside one.
pub(crate) fn blocking<T: Send>(call: impl FnOnce() -> T + Send) -> T {
    if tokio::runtime::Handle::try_current().is_err() {
        return call();
    }
    std::thread::scope(|scope| match scope.spawn(call).join() {
        Ok(value) => value,
        Err(panic) => std::panic::resume_unwind(panic),
    })
}

#[cfg(test)]
mod tests {
    use mesh::persona_fixtures::{CREATED, Seeds, persona, public};

    use super::*;

    fn seeds(tag: &'static str, base: u8) -> Seeds {
        Seeds {
            tag,
            document: base,
            author: base + 1,
            carrier: base + 2,
        }
    }

    #[test]
    fn this_device_is_picked_by_its_author_key() {
        let ring = persona(
            30,
            CREATED,
            &[seeds("aaaaaaaaaaaaaaaa", 31), seeds("bbbbbbbbbbbbbbbb", 34)],
        );
        let texts: Vec<&str> = ring.iter().map(|d| d.device_document.as_str()).collect();
        let master = public(30);
        for device in &ring {
            let picked = this_device_document(
                &master,
                &device.author_key(),
                &device.persona_document,
                texts.iter().copied(),
            )
            .unwrap();
            assert_eq!(picked.device, device.device_document);
        }
        // Negative controls: a key no document lists, and another master.
        assert!(
            this_device_document(&master, &public(99), &ring[0].persona_document, texts.clone())
                .is_err()
        );
        let other = this_device_document(
            &public(29),
            &ring[0].author_key(),
            &ring[0].persona_document,
            texts,
        );
        assert!(other.is_err());
    }
}

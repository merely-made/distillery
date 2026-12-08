// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Test personas: signed persona and device documents for devices whose
//! author key and carrier key are their own (persona document D4, D53).
//!
//! Test-only: built under `cfg(test)` and, for other crates' tests, behind
//! the `fixtures` feature. The keys come from fixed seeds.

use std::convert::Infallible;

use identity::Ed25519Keypair;
use insigne::document::Role;
use insigne::document::device::DeviceDocument;
use insigne::document::persona::PersonaDocument;

use crate::author::MeshAuthor;
use crate::wire::MeshEvent;

/// The time every fixture document is signed at.
pub const CREATED: &str = "2026-12-08T00:00:00Z";
/// The label each fixture device lists its author and carrier key under.
pub const LABEL: &str = "mesh";

/// The keypair made from a seed of `seed` repeated.
pub fn key(seed: u8) -> Ed25519Keypair {
    Ed25519Keypair::from_seed([seed; 32])
}

/// The public key of [`key`].
pub fn public(seed: u8) -> [u8; 32] {
    key(seed).public_key().to_bytes()
}

fn signer(key: &Ed25519Keypair) -> impl FnOnce(&[u8; 64]) -> Result<[u8; 64], Infallible> + '_ {
    |hash_data| Ok(key.sign(hash_data).to_bytes())
}

fn text(object: serde_json::Map<String, serde_json::Value>) -> String {
    serde_json::Value::Object(object).to_string()
}

/// One device of a test persona, by seeds.
#[derive(Clone, Copy)]
pub struct Seeds {
    /// The device's tag in the persona document.
    pub tag: &'static str,
    /// Seed of the key that signs the device document.
    pub document: u8,
    /// Seed of the author key.
    pub author: u8,
    /// Seed of the carrier key.
    pub carrier: u8,
}

/// A listed device: its author, carrier key, and both signed documents.
pub struct ListedDevice {
    /// The device's author, naming the persona and signing in process.
    pub author: MeshAuthor,
    /// The carrier key the device document lists.
    pub carrier: [u8; 32],
    /// The signed persona document, as text.
    pub persona_document: String,
    /// The signed device document, as text.
    pub device_document: String,
}

impl ListedDevice {
    /// The author key.
    pub fn author_key(&self) -> [u8; 32] {
        self.author.public_key()
    }

    /// The event by which this device presents its documents.
    pub fn presented(&self) -> MeshEvent {
        MeshEvent::DevicePresented {
            persona_document: self.persona_document.clone(),
            device_document: self.device_document.clone(),
        }
    }
}

/// A persona with master key `master` listing `devices`, each with its own
/// author and carrier key under [`LABEL`], all signed at `created`. Each
/// device's author names the persona and signs in process.
pub fn persona(master: u8, created: &str, devices: &[Seeds]) -> Vec<ListedDevice> {
    let master_key = public(master);
    let mut listing = PersonaDocument::new(master_key);
    for seeds in devices {
        listing = listing
            .with_device(seeds.tag, public(seeds.document))
            .unwrap();
    }
    let persona_document = text(listing.sign(created, signer(&key(master))).unwrap());
    devices
        .iter()
        .map(|seeds| {
            let device = DeviceDocument::new(&listing, seeds.tag)
                .unwrap()
                .with_key(Role::Author, LABEL, public(seeds.author))
                .unwrap()
                .with_key(Role::Carrier, LABEL, public(seeds.carrier))
                .unwrap();
            let signed = device.sign(created, signer(&key(seeds.document)));
            let held = key(seeds.author);
            ListedDevice {
                author: MeshAuthor::elsewhere(public(seeds.author), master_key, move |bytes| {
                    Ok(held.sign(bytes).to_bytes())
                }),
                carrier: public(seeds.carrier),
                persona_document: persona_document.clone(),
                device_document: text(signed.unwrap()),
            }
        })
        .collect()
}

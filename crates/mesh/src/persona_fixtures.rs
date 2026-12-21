use std::convert::Infallible;

use identity::Ed25519Keypair;
use insigne::document::Role;
use insigne::document::device::DeviceDocument;
use insigne::document::persona::PersonaDocument;

use crate::author::MeshAuthor;
use crate::wire::MeshEvent;

pub const CREATED: &str = "2026-12-08T00:00:00Z";
pub const LABEL: &str = "mesh";

pub fn key(seed: u8) -> Ed25519Keypair {
    Ed25519Keypair::from_seed([seed; 32])
}

pub fn public(seed: u8) -> [u8; 32] {
    key(seed).public_key().to_bytes()
}

fn signer(key: &Ed25519Keypair) -> impl FnOnce(&[u8; 64]) -> Result<[u8; 64], Infallible> + '_ {
    |hash_data| Ok(key.sign(hash_data).to_bytes())
}

fn text(object: serde_json::Map<String, serde_json::Value>) -> String {
    serde_json::Value::Object(object).to_string()
}

#[derive(Clone, Copy)]
pub struct Seeds {
    pub tag: &'static str,
    pub document: u8,
    pub author: u8,
    pub carrier: u8,
}

pub struct ListedDevice {
    pub author: MeshAuthor,
    pub carrier: [u8; 32],
    pub persona_document: String,
    pub device_document: String,
}

impl ListedDevice {
    pub fn author_key(&self) -> [u8; 32] {
        self.author.public_key()
    }

    pub fn presented(&self) -> MeshEvent {
        MeshEvent::DevicePresented {
            persona_document: self.persona_document.clone(),
            device_document: self.device_document.clone(),
        }
    }
}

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

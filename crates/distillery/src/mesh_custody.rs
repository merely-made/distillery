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

pub const MESH_DEVICE_LABEL: &str = "mesh";

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CustodyError {
    #[error("custody is locked")]
    Locked,
    #[error("custody: {0}")]
    Refused(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshDocuments {
    pub persona: String,
    pub device: String,
}

pub trait MeshCustody: Send + Sync {
    fn master_public_key(&self) -> [u8; 32];

    fn carrier_keypair(&self) -> Result<DeviceKeypair, CustodyError>;

    fn author_public_key(&self) -> Result<[u8; 32], CustodyError>;

    fn author_sign(&self, bytes: &[u8]) -> Result<[u8; 64], CustodyError>;

    fn documents(&self) -> Result<MeshDocuments, CustodyError>;
}

pub fn custody_author(custody: Arc<dyn MeshCustody>) -> Result<MeshAuthor, CustodyError> {
    let public = blocking(|| custody.author_public_key())?;
    let persona = custody.master_public_key();
    Ok(MeshAuthor::elsewhere(public, persona, move |bytes| {
        blocking(|| custody.author_sign(bytes)).map_err(|error| error.to_string())
    }))
}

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

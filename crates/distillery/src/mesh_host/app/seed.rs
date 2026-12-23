use std::sync::Arc;

use mesh::MESH_AUTHOR_SALT;
use personae::{IdentityProvider, InMemoryProvider};
use zeroize::Zeroizing;

use super::{AppError, HostSettings, InstalledAuthority};
use crate::mesh_host::settings::hex32;

pub fn read_identity(settings: &HostSettings) -> Result<InMemoryProvider, AppError> {
    let path = settings
        .identity
        .path
        .as_ref()
        .ok_or_else(|| AppError::Identity("identity.path is not set".into()))?;
    let path = if path.is_absolute() {
        path.clone()
    } else {
        settings.data_root.join(path)
    };
    let text = Zeroizing::new(std::fs::read_to_string(&path).map_err(|e| {
        AppError::Identity(format!(
            "cannot read the seed file {}: {e}. A person must create it: 64 hex characters from a secure random source, kept private to this machine",
            path.display()
        ))
    })?);
    let seed = Zeroizing::new(hex32(&text, "the seed file")?);
    Ok(InMemoryProvider::from_seed(*seed))
}

pub fn keys(settings: &HostSettings) -> Result<([u8; 32], [u8; 32]), AppError> {
    let provider = read_identity(settings)?;
    let key = provider
        .derive_keypair(MESH_AUTHOR_SALT)
        .map_err(|e| AppError::Identity(e.to_string()))?;
    Ok((key.public_key().to_bytes(), provider.persona_public_key().to_bytes()))
}

pub fn open(settings: &HostSettings) -> Result<InstalledAuthority, AppError> {
    let provider = read_identity(settings)?;
    Ok(InstalledAuthority::open(
        &settings.data_root,
        Arc::new(provider),
        String::from("seed file on this host's disk"),
    )?)
}

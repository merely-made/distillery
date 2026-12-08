// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The custodian identity (persona document D52): the host connects to the
//! installed custodian as app `distillery`, declaring what it uses, and
//! takes this device's keys and documents from it.

use std::sync::Arc;

use castellan_client::custody_identity::CustodyIdentity;
use ostiary::app_admission::configured_app_endpoint;

use super::{AppError, HostSettings, InstalledAuthority};
use crate::mesh_custody::{CUSTODY_APP, CustodianMesh, MeshCustody, declaration};

/// Connect as app `distillery` and check the profile custody speaks as.
fn connect(settings: &HostSettings) -> Result<Arc<CustodyIdentity>, AppError> {
    let endpoint = settings
        .identity
        .endpoint
        .clone()
        .unwrap_or_else(configured_app_endpoint);
    let identity = CustodyIdentity::connect_declared_at_timeout(
        &endpoint,
        CUSTODY_APP,
        declaration(),
        settings.identity.custody_timeout(),
    )
    .map_err(|error| match error.is_pending() {
        true => AppError::CustodyWaiting(format!(
            "the custodian at {endpoint} is locked or not running: {error}"
        )),
        false => AppError::Identity(format!("custody at {endpoint}: {error}")),
    })?;
    let wanted = settings.identity.profile.as_str();
    match identity.profile() {
        Some(profile) if profile.0 == wanted => Ok(Arc::new(identity)),
        speaks => Err(AppError::Identity(format!(
            "identity.profile is {wanted:?} but the custodian speaks as {}",
            speaks.map_or_else(|| "no profile".to_owned(), |p| format!("{:?}", p.0))
        ))),
    }
}

fn mesh(settings: &HostSettings, identity: Arc<CustodyIdentity>) -> CustodianMesh {
    CustodianMesh::new(identity, settings.identity.device_name.clone())
}

/// This device's carrier key, which peers list, and its persona's master key.
pub fn keys(settings: &HostSettings) -> Result<([u8; 32], [u8; 32]), AppError> {
    let custody = mesh(settings, connect(settings)?);
    let key = custody.carrier_keypair().map_err(|error| {
        AppError::Identity(format!("this device's carrier key: {error}"))
    })?;
    let carrier = personae::CarrierKeypair::keypair(&key)
        .public_key()
        .to_bytes();
    Ok((carrier, custody.master_public_key()))
}

/// The installed authority over this device's keys in custody.
pub async fn open(settings: &HostSettings) -> Result<InstalledAuthority, AppError> {
    let owned = settings.clone();
    let identity = tokio::task::spawn_blocking(move || connect(&owned))
        .await
        .map_err(|error| AppError::Other(format!("custody connection: {error}")))??;
    let protection = identity.protection();
    let custody = Arc::new(mesh(settings, identity));
    Ok(InstalledAuthority::open_custody(
        &settings.data_root,
        custody,
        protection,
    )?)
}

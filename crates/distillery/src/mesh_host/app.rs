// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What `distillery-host` does with its settings (P6, D61): open the
//! identity, bind a resident with the courier and discovery the settings
//! name, and say where it can be reached.

use std::sync::Arc;
use std::time::Duration;

use mesh::{
    AvailabilityPolicy, ErasurePolicy, HostFacts, KeepBound, LeasePolicy, MESH_AUTHOR_SALT,
    MeshRetentionPolicy, MeshStore, PayloadRule, PolicyRevision,
};
use muniment::RedbBackend;
use personae::vault::ProfileId;
use personae::{IdentityProvider, InMemoryProvider};
use zeroize::Zeroizing;

use crate::mesh_host::courier::TransportCourier;
use crate::mesh_host::discovery::{DiscoveryPlan, ListedPeerAddr};
use crate::mesh_host::settings::{HostSettings, SettingsError, hex32, to_hex};
use crate::mesh_host::{HostConfig, TransportBlobSpace};
use crate::{
    InstalledAuthority, InstalledError, ResidentAuthority, ResidentSettings, RetentionSettings,
};

/// Why the host could not start.
#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error(transparent)]
    Settings(#[from] SettingsError),
    /// A person has to supply the identity; the message says what.
    #[error("identity: {0}")]
    Identity(String),
    #[error(transparent)]
    Installed(#[from] InstalledError),
    #[error("{0}")]
    Other(String),
}

/// The settings projected into the discovery plan.
pub fn discovery_plan(settings: &HostSettings) -> Result<DiscoveryPlan, AppError> {
    let mut peers = Vec::new();
    for listed in &settings.discovery.peers {
        peers.push(ListedPeerAddr {
            key: hex32(&listed.key, "discovery.peers key")?,
            addr: listed.addr,
        });
    }
    Ok(DiscoveryPlan {
        mdns: settings.discovery.mdns,
        peers,
    })
}

/// The resident cadences the settings name.
pub fn resident_settings(settings: &HostSettings) -> ResidentSettings {
    let r = &settings.resident;
    ResidentSettings {
        tick_every: Duration::from_millis(r.tick_ms),
        maintenance_every: (r.maintenance_secs > 0).then(|| Duration::from_secs(r.maintenance_secs)),
        blob_gc_every: Duration::from_secs(r.blob_gc_secs),
        retention: RetentionSettings {
            collect_after_checkpoint: r.collect_after_checkpoint,
        },
        bind: if settings.loopback() {
            transport::BindIps::LOOPBACK
        } else {
            transport::BindIps::WILDCARD
        },
    }
}

/// Read the seed file the settings name. The file text and the seed are
/// wiped on drop.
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

/// What `--check` prints: the effective settings and the transport key other
/// hosts list.
pub fn describe(settings: &HostSettings) -> String {
    let mut out = format!(
        "{settings:#?}\nidentity source: seed-file {}\n",
        settings.identity.path.as_deref().map(|p| p.display().to_string()).unwrap_or_default()
    );
    match read_identity(settings).and_then(|provider| {
        provider
            .derive_keypair(MESH_AUTHOR_SALT)
            .map_err(|e| AppError::Identity(e.to_string()))
    }) {
        Ok(key) => out.push_str(&format!(
            "transport key (list this on peers): {}\n",
            to_hex(&key.public_key().to_bytes())
        )),
        Err(error) => out.push_str(&format!("{error}\n")),
    }
    out
}

/// Bind a resident host from settings.
pub async fn start(settings: &HostSettings) -> Result<ResidentAuthority<RedbBackend>, AppError> {
    settings.validate()?;
    let provider = read_identity(settings)?;
    std::fs::create_dir_all(&settings.data_root)
        .map_err(|e| AppError::Other(format!("data_root: {e}")))?;
    InstalledAuthority::configure(&settings.data_root, ProfileId(settings.identity.profile.clone()))?;
    let authority = InstalledAuthority::open(
        &settings.data_root,
        Arc::new(provider),
        String::from("seed file on this host's disk"),
    )?;
    let mesh_id = settings.mesh_id_bytes()?;
    let paths = authority.paths(mesh_id);
    paths
        .prepare()
        .map_err(|e| AppError::Other(format!("data_root: {e}")))?;
    let author = authority.mesh_author()?;
    let lease = LeasePolicy {
        max_skew_ms: settings.lease.max_skew_ms,
    };
    let policy = MeshRetentionPolicy {
        revision: PolicyRevision(mesh_id),
        checkpoint_authority: author.public_key().to_bytes(),
        availability: AvailabilityPolicy {
            promised_floor: KeepBound::Forever,
        },
        erasure: ErasurePolicy {
            privacy_ceiling: KeepBound::UntilCheckpoint,
            terminal_job_payload: PayloadRule::EraseTerminalAtCheckpoint,
        },
        lease,
    };
    let store = MeshStore::at_path_with_retention(paths.mesh_store_path(), policy)
        .map_err(|e| AppError::Other(format!("mesh store: {e}")))?;
    let attestation = authority.mesh_author_attestation()?;
    let (delivery, device, facts) = (
        settings.courier.delivery(),
        settings.device.policy()?,
        HostFacts {
            memory_mib: settings.device.memory_mib,
            gpu: settings.device.gpu,
        },
    );
    let resident = authority
        .bind_resident_discovering(
            mesh_id,
            store,
            resident_settings(settings),
            discovery_plan(settings)?,
            settings.listen_port(),
            move |space: Arc<TransportBlobSpace>, transport| {
                let mut config = HostConfig::supervised(space.clone());
                config.courier = Arc::new(
                    TransportCourier::for_mesh(transport, space.store().clone(), mesh_id)
                        .with_settings(delivery),
                );
                config.facts = facts;
                config.policy = device;
                config.lease = lease;
                config.delivery = delivery;
                config
            },
        )
        .await
        .map_err(|error| match (error, settings.listen_port()) {
            (InstalledError::Transport(e), Some(port)) => AppError::Other(format!(
                "cannot listen on port {port}: {e}. Another program, or another host, may be using it; set a different `port` in the settings file"
            )),
            (other, _) => other.into(),
        })?;
    resident
        .authority()
        .host()
        .announce(attestation)
        .await
        .map_err(|e| AppError::Other(format!("announce: {e}")))?;
    Ok(resident)
}

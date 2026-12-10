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

use insigne::document::did_key::did_key;
use mesh::{
    Accepted, AvailabilityPolicy, ErasurePolicy, HostFacts, KeepBound, LeasePolicy, MeshRetentionPolicy,
    MeshStore, PayloadRule, PolicyRevision,
};
use muniment::RedbBackend;
use personae::vault::ProfileId;
use transport::Transport;

use crate::mesh_custody::CustodyError;
use crate::mesh_host::courier::TransportCourier;
use crate::mesh_host::discovery::{DiscoveryPlan, ListedPeerAddr};
use crate::mesh_host::settings::{HostSettings, SettingsError, hex32, to_hex};
use crate::mesh_host::{HostConfig, TransportBlobSpace};
use crate::{
    InstalledAuthority, InstalledError, ResidentAuthority, ResidentSettings, RetentionSettings,
};

#[cfg(feature = "custodian")]
mod custodian;
#[cfg(feature = "seed-identity")]
mod seed;
#[cfg(feature = "seed-identity")]
pub use seed::read_identity;

/// Why the host could not start.
#[derive(Debug, thiserror::Error)]
pub enum AppError {
    #[error(transparent)]
    Settings(#[from] SettingsError),
    /// A person has to supply the identity; the message says what.
    #[error("identity: {0}")]
    Identity(String),
    /// The custodian is locked or not running: it may answer later (D62).
    #[error("custody: {0}")]
    CustodyWaiting(String),
    #[error(transparent)]
    Installed(InstalledError),
    #[error("{0}")]
    Other(String),
}

impl From<InstalledError> for AppError {
    fn from(error: InstalledError) -> Self {
        match error {
            InstalledError::Custody(CustodyError::Locked) => {
                Self::CustodyWaiting(CustodyError::Locked.to_string())
            },
            other => Self::Installed(other),
        }
    }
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
        redial_ceiling: Duration::from_secs(settings.discovery.redial_ceiling_secs),
    }
}

/// What `--check` prints: the effective settings, the carrier key other
/// hosts list and this host's persona, or why there are none (custody
/// locked or unreachable), and the personas it accepts.
pub fn describe(settings: &HostSettings) -> String {
    let mut out = format!("{settings:#?}\nidentity source: {}\n", settings.identity.source);
    let persona = match keys(settings) {
        Ok((carrier, persona)) => {
            out.push_str(&format!(
                "carrier key (list this on peers): {}\npersona: {}\n",
                to_hex(&carrier),
                did_key(&persona)
            ));
            Some(persona)
        },
        Err(error) => {
            out.push_str(&format!("{error}\n"));
            None
        },
    };
    out.push_str(&accepting(settings, persona));
    out
}

/// The personas a host accepts, as did:keys: its own, then the settings'.
fn accepting(settings: &HostSettings, own: Option<[u8; 32]>) -> String {
    let listed = match settings.accepted_personas() {
        Ok(listed) => listed,
        Err(error) => return format!("{error}\n"),
    };
    let mut out = String::from("accepts personas:\n");
    match own {
        Some(own) => out.push_str(&format!("  {} (this host's own)\n", did_key(&own))),
        None => out.push_str("  this host's own\n"),
    }
    for master in listed.iter().filter(|master| Some(**master) != own) {
        out.push_str(&format!("  {}\n", did_key(master)));
    }
    out
}

/// This host's carrier key and its persona's master key.
fn keys(settings: &HostSettings) -> Result<([u8; 32], [u8; 32]), AppError> {
    match settings.identity.is_custodian() {
        true => custodian::keys(settings),
        false => seed::keys(settings),
    }
}

/// A started host and the persona it speaks for.
pub struct Hosting {
    /// The bound resident.
    pub resident: ResidentAuthority<RedbBackend>,
    /// The persona's master key.
    pub persona: [u8; 32],
}

impl Hosting {
    /// The line a started host prints: where it can be reached, and as whom.
    ///
    /// # Errors
    ///
    /// The transport gave no ticket.
    pub async fn listening_line(&self) -> Result<String, AppError> {
        let resident = &self.resident;
        let key = to_hex(&resident.transport().carrier().local_peer_id().to_bytes());
        let author = to_hex(&resident.authority().host().me());
        let ticket = resident
            .transport()
            .ticket()
            .await
            .map_err(|e| AppError::Other(format!("ticket: {e}")))?;
        let mesh = to_hex(&resident.authority().host().synced().mesh_id());
        let persona = did_key(&self.persona);
        Ok(format!(
            "listening key={key} author={author} persona={persona} mesh={mesh} ticket={ticket}"
        ))
    }
}

/// Open the installed authority over the identity the settings name.
async fn open(settings: &HostSettings) -> Result<InstalledAuthority, AppError> {
    match settings.identity.is_custodian() {
        true => custodian::open(settings).await,
        false => seed::open(settings),
    }
}

/// Builds without the custodian client refuse that source.
#[cfg(not(feature = "custodian"))]
mod custodian {
    use super::{AppError, HostSettings, InstalledAuthority};

    fn refused() -> AppError {
        AppError::Identity(
            "this build has no custodian client: build distillery-host with the `custodian` feature"
                .into(),
        )
    }

    pub fn keys(_: &HostSettings) -> Result<([u8; 32], [u8; 32]), AppError> {
        Err(refused())
    }

    pub async fn open(_: &HostSettings) -> Result<InstalledAuthority, AppError> {
        Err(refused())
    }
}

/// Builds without `seed-identity` read no master seed.
#[cfg(not(feature = "seed-identity"))]
mod seed {
    use super::{AppError, HostSettings, InstalledAuthority};

    fn refused() -> AppError {
        AppError::Identity(
            "source \"seed-file\" is for tests and fixtures, and this build reads no master seed"
                .into(),
        )
    }

    pub fn keys(_: &HostSettings) -> Result<([u8; 32], [u8; 32]), AppError> {
        Err(refused())
    }

    pub fn open(_: &HostSettings) -> Result<InstalledAuthority, AppError> {
        Err(refused())
    }
}

/// [`start`], and if the custodian is locked or not running and the settings
/// say to wait (`identity.wait_for_custody`, D62), again every
/// `identity.retry_secs` until it answers. `waiting` hears each such
/// refusal. Nothing is bound while waiting.
pub async fn start_when_custody_answers(
    settings: &HostSettings,
    waiting: impl FnMut(&AppError),
) -> Result<Hosting, AppError> {
    let retry = settings
        .identity
        .waits_for_custody()
        .then(|| settings.identity.custody_retry());
    retrying(retry, waiting, || host(settings)).await
}

/// Run `attempt` until it gives anything but [`AppError::CustodyWaiting`],
/// pausing `retry` between attempts; with no `retry`, once.
async fn retrying<T, F>(
    retry: Option<Duration>,
    mut waiting: impl FnMut(&AppError),
    mut attempt: impl FnMut() -> F,
) -> Result<T, AppError>
where
    F: Future<Output = Result<T, AppError>>,
{
    loop {
        match (attempt().await, retry) {
            (Err(error @ AppError::CustodyWaiting(_)), Some(retry)) => {
                waiting(&error);
                tokio::time::sleep(retry).await;
            },
            (other, _) => return other,
        }
    }
}

/// Bind a resident host from settings: one attempt.
pub async fn start(settings: &HostSettings) -> Result<ResidentAuthority<RedbBackend>, AppError> {
    Ok(host(settings).await?.resident)
}

/// [`start`], keeping the persona the host speaks for.
pub async fn host(settings: &HostSettings) -> Result<Hosting, AppError> {
    settings.validate()?;
    std::fs::create_dir_all(&settings.data_root)
        .map_err(|e| AppError::Other(format!("data_root: {e}")))?;
    InstalledAuthority::configure(&settings.data_root, ProfileId(settings.identity.profile.clone()))?;
    let authority = open(settings).await?;
    let mesh_id = match settings.mesh_id_bytes()? {
        Some(named) => named,
        None => authority.personal_mesh_id()?,
    };
    let persona = authority.master_public_key();
    let accepted = Accepted::new(settings.accepted_personas()?);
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
        checkpoint_authority: author.public_key(),
        retired_authorities: Vec::new(),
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
    // An attested host announces; a host in custody presents at bind.
    let attestation = match settings.identity.is_custodian() {
        true => None,
        false => Some(authority.mesh_author_attestation()?),
    };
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
            accepted,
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
    if let Some(attestation) = attestation {
        resident
            .authority()
            .host()
            .announce(attestation)
            .await
            .map_err(|e| AppError::Other(format!("announce: {e}")))?;
    }
    Ok(Hosting { resident, persona })
}

#[cfg(test)]
mod tests;

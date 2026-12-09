// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Installed-product authority: a persisted Personae choice plus private paths.
//!
//! This module deliberately owns neither scheduler nor device policy. A caller
//! supplies the mesh store, its retention policy, [`crate::mesh_host::HostConfig`],
//! and [`crate::ResidentSettings`] when it binds a resident. Those are mesh
//! and device facts, not preferences Distillery may quietly invent.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::mesh_custody::{CustodyError, MeshCustody, blocking, custody_author};
use crate::mesh_host::discovery::DiscoveryPlan;
use crate::mesh_host::{HostConfig, MeshHost};
use crate::presence::{PresentError, Presence};
use insigne::DerivedKeyAttestation;
use mesh::{Accepted, MESH_AUTHOR_SALT, MeshAuthor, MeshStore, SyncedMesh};
use muniment::Backend;
use murm_sync::IrohOverlay;
use murm_sync::overlay::MdnsDiscoveryMode;
use personae::vault::ProfileId;
use personae::{CarrierKeypair, DerivedKeypair, DeviceKeypair, IdentityError, IdentityProvider};
use serde::{Deserialize, Serialize};
use transport::{IrohTransport, TransportError};

use crate::{ResidentAuthority, ResidentError, ResidentSettings, ResidentStorage};

/// The fixed context the personal mesh id is derived under (persona
/// document D56): `blake3::derive_key` of it and the persona's UUID.
///
/// The id is **derived, not configured**: a personal mesh belongs to the
/// persona that speaks for this installation, so every device of it, and a
/// machine that holds no master (D41), computes the same id. A different
/// persona gets a different one, with no stored value to drift.
pub const DISTILLERY_MESH_CONTEXT: &str = "distillery.personal-mesh.v1";

/// The salt the personal mesh id was derived under before D56: the public
/// key of a keypair derived from the master. No longer used; data under an
/// id named this way stays where it is (D31).
pub const DISTILLERY_MESH_SALT: &[u8] = b"distillery-personal-mesh";

const DISTILLERY_DIR: &str = "distillery";
const SETTINGS_FILENAME: &str = "settings.json";
const MESHES_DIR: &str = "meshes";
const MESH_STORE_FILENAME: &str = "mesh.redb";
const BLOB_STORE_DIR: &str = "blobs";

/// Product-owned settings path: `<data_root>/distillery/settings.json`.
pub fn distillery_settings_path(data_root: &Path) -> PathBuf {
    data_root.join(DISTILLERY_DIR).join(SETTINGS_FILENAME)
}

/// The one durable choice Distillery makes before a mesh is opened.
///
/// The profile is an explicit Personae profile id, not an environment seed or
/// an application-local replacement identity. Its secret stays in the shared
/// Personae vault; this file carries only the public-facing profile name.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InstalledSettings {
    /// scope=application; movement=local-only; mutability=restart-required;
    /// security=ordinary. The Personae profile authorized to speak for this
    /// installed Distillery instance.
    pub profile: String,
}

impl InstalledSettings {
    /// Record an explicitly selected profile.
    pub fn new(profile: ProfileId) -> Result<Self, InstalledSettingsError> {
        let settings = Self { profile: profile.0 };
        settings.validate()?;
        Ok(settings)
    }

    /// Recover the typed Personae profile id.
    pub fn profile_id(&self) -> ProfileId {
        ProfileId(self.profile.clone())
    }

    /// Reject a non-choice instead of treating it as a hidden default profile.
    pub fn validate(&self) -> Result<(), InstalledSettingsError> {
        if self.profile.trim().is_empty() {
            return Err(InstalledSettingsError::InvalidProfile);
        }
        Ok(())
    }

    /// Load settings. An absent file means the product has not been configured.
    pub fn load(data_root: &Path) -> Result<Option<Self>, InstalledSettingsError> {
        let path = distillery_settings_path(data_root);
        let text = match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(InstalledSettingsError::file(&path, error)),
        };
        let settings: Self = serde_json::from_str(&text)
            .map_err(|error| InstalledSettingsError::file(&path, error))?;
        settings.validate()?;
        Ok(Some(settings))
    }

    /// Save through Pandect's recoverable temporary/backup replacement.
    pub fn save(&self, data_root: &Path) -> Result<(), InstalledSettingsError> {
        self.validate()?;
        let path = distillery_settings_path(data_root);
        let mut json = serde_json::to_string_pretty(self)
            .map_err(|error| InstalledSettingsError::file(&path, error))?;
        json.push('\n');
        muniment::atomic_file::write_bytes_with_backup(&path, json.as_bytes())
            .map_err(|error| InstalledSettingsError::file(&path, error))
    }
}

/// A persisted settings failure.
#[derive(Debug, thiserror::Error)]
pub enum InstalledSettingsError {
    /// A file could not be read, parsed, or replaced.
    #[error("Distillery settings at {path}: {message}")]
    File {
        /// The failing file.
        path: String,
        /// The operating-system or serialization error.
        message: String,
    },
    /// The profile field did not name a profile.
    #[error("Distillery settings name an empty Personae profile")]
    InvalidProfile,
}

impl InstalledSettingsError {
    fn file(path: &Path, error: impl std::fmt::Display) -> Self {
        Self::File {
            path: path.display().to_string(),
            message: error.to_string(),
        }
    }
}

/// Private durable paths for one configured mesh.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistilleryPaths {
    root: PathBuf,
    mesh_id: [u8; 32],
}

impl DistilleryPaths {
    /// Build paths under the installed product root.
    pub fn for_mesh(data_root: &Path, mesh_id: [u8; 32]) -> Self {
        Self {
            root: data_root
                .join(DISTILLERY_DIR)
                .join(MESHES_DIR)
                .join(hex(mesh_id)),
            mesh_id,
        }
    }

    /// The mesh this path set belongs to.
    pub fn mesh_id(&self) -> [u8; 32] {
        self.mesh_id
    }

    /// Parent directory for this mesh's private state.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Create the product-private directory before the mesh owner opens its
    /// caller-configured store there.
    ///
    /// This is filesystem mechanism only. It does not choose a retention or
    /// admission policy and does not open either store.
    pub fn prepare(&self) -> std::io::Result<()> {
        fs::create_dir_all(&self.root)
    }

    /// The redb database path a mesh-policy owner may open.
    pub fn mesh_store_path(&self) -> PathBuf {
        self.root.join(MESH_STORE_FILENAME)
    }

    /// The persistent blob-store root mounted by the resident.
    pub fn blob_store_root(&self) -> PathBuf {
        self.root.join(BLOB_STORE_DIR)
    }
}

/// The key a transport binds.
pub enum TransportKey {
    /// Derived from the master and attested: the mesh author key, which is
    /// also the transport key (ruling 92; admitted until P5, D58).
    Derived(DerivedKeypair),
    /// This device's carrier key, released by custody (D3, D4).
    Device(DeviceKeypair),
}

impl TransportKey {
    /// The public key, which peers list and dial.
    pub fn public_key(&self) -> [u8; 32] {
        match self {
            Self::Derived(key) => key.keypair().public_key().to_bytes(),
            Self::Device(key) => key.keypair().public_key().to_bytes(),
        }
    }

    fn builder(&self) -> transport::IrohTransportBuilder<'static> {
        match self {
            Self::Derived(key) => IrohTransport::builder_for(key),
            Self::Device(key) => IrohTransport::builder_for(key),
        }
    }
}

/// Where the installed lane's keys come from.
enum Keys {
    /// An identity provider over the master: keys derived and attested.
    Derived(Arc<dyn IdentityProvider>),
    /// This device's own keys and documents, in custody.
    Custody(Arc<dyn MeshCustody>),
}

/// A configured, unlocked installed identity.
///
/// It is intentionally useful before a resident exists: callers can expose
/// the selected profile and its protection, make the mesh author, or supply
/// the transport identity while their mesh and device owners assemble their
/// respective facts.
pub struct InstalledAuthority {
    data_root: PathBuf,
    settings: InstalledSettings,
    keys: Keys,
    protection: String,
}

impl InstalledAuthority {
    /// Persist the explicit profile selection for this installation.
    pub fn configure(
        data_root: &Path,
        profile: ProfileId,
    ) -> Result<InstalledSettings, InstalledError> {
        let settings = InstalledSettings::new(profile)?;
        settings.save(data_root)?;
        Ok(settings)
    }

    /// The salts the installed lane derives from on the attested way: the
    /// mesh author, also the transport identity (ruling 92). This is what a
    /// resident releases to a lane outside it (dramatis repo plan, D11); the
    /// master never comes with it. The personal mesh's name needs no salt
    /// since D56.
    pub fn release_salts() -> Vec<Vec<u8>> {
        vec![MESH_AUTHOR_SALT.to_vec()]
    }

    /// Open over the configured profile's identity, which the caller supplies:
    /// keys derived from the master and attested on the board. For tests,
    /// fixtures, and devices admitted by attestation until P5 (D58).
    ///
    /// Distillery opens no vault (dramatis repo plan, D5): djinn opens the
    /// profile [`InstalledSettings::profile_id`] names and hands in either the
    /// unlocked vault (its own resident lane) or the keys it released for
    /// [`Self::release_salts`]. `protection` is the custodian's account of
    /// what protects that identity at rest, shown and never guessed. An
    /// unconfigured product is refused rather than bound to a guessed face.
    pub fn open(
        data_root: &Path,
        identity: Arc<dyn IdentityProvider>,
        protection: impl Into<String>,
    ) -> Result<Self, InstalledError> {
        Self::opened(data_root, Keys::Derived(identity), protection.into())
    }

    /// Open over this device's own keys in custody (D3, D4, D52): the
    /// transport binds its carrier key, the mesh author signs in custody and
    /// names the persona, and no key is derived from a master. A resident
    /// bound this way presents its documents at start and whenever they
    /// change.
    pub fn open_custody(
        data_root: &Path,
        custody: Arc<dyn MeshCustody>,
        protection: impl Into<String>,
    ) -> Result<Self, InstalledError> {
        Self::opened(data_root, Keys::Custody(custody), protection.into())
    }

    fn opened(data_root: &Path, keys: Keys, protection: String) -> Result<Self, InstalledError> {
        let settings = InstalledSettings::load(data_root)?.ok_or(InstalledError::Unconfigured)?;
        Ok(Self {
            data_root: data_root.to_path_buf(),
            settings,
            keys,
            protection,
        })
    }

    /// The private application root supplied by the installed host.
    pub fn data_root(&self) -> &Path {
        &self.data_root
    }

    /// The persisted settings that selected this identity.
    pub fn settings(&self) -> &InstalledSettings {
        &self.settings
    }

    /// The Personae profile this installed port speaks as.
    pub fn profile(&self) -> ProfileId {
        self.settings.profile_id()
    }

    /// The custodian's account of how the selected profile is protected at
    /// rest.
    pub fn protection(&self) -> &str {
        &self.protection
    }

    /// The persona's master public key.
    pub fn master_public_key(&self) -> [u8; 32] {
        match &self.keys {
            Keys::Derived(identity) => identity.master_public_key().to_bytes(),
            Keys::Custody(custody) => custody.master_public_key(),
        }
    }

    /// The key the transport binds. Attested: the mesh author key, derived
    /// under the selected profile (vault lock plan, rulings 2, 44 and 92).
    /// In custody: this device's carrier key. The master never reaches the
    /// transport. Errors while custody or the vault is locked.
    pub fn transport_identity(&self) -> Result<TransportKey, InstalledError> {
        match &self.keys {
            Keys::Derived(identity) => Ok(TransportKey::Derived(
                identity.derived_keypair(MESH_AUTHOR_SALT)?,
            )),
            Keys::Custody(custody) => Ok(TransportKey::Device(custody.carrier_keypair()?)),
        }
    }

    /// The mesh author. Attested: the key derived under the selected
    /// profile, signing in process and naming no persona. In custody: this
    /// device's author key, signing in custody and naming the persona (D53).
    pub fn mesh_author(&self) -> Result<MeshAuthor, InstalledError> {
        match &self.keys {
            Keys::Derived(identity) => Ok(MeshAuthor::in_process(
                &identity.derive_keypair(MESH_AUTHOR_SALT)?,
            )),
            Keys::Custody(custody) => Ok(custody_author(custody.clone())?),
        }
    }

    /// The mesh this persona's personal ring uses (D56): a hash of
    /// [`DISTILLERY_MESH_CONTEXT`] and the persona's UUID, the same on every
    /// device, either way of opening, and across rotations.
    pub fn personal_mesh_id(&self) -> Result<[u8; 32], InstalledError> {
        Ok(mesh::persona_mesh_id(
            DISTILLERY_MESH_CONTEXT,
            &self.master_public_key(),
        ))
    }

    /// The evidence peers need to connect this device's mesh author, which is
    /// also its transport identity (ruling 92), to the persona that authorized
    /// it. Only on the attested way: a device in custody presents documents.
    pub fn mesh_author_attestation(&self) -> Result<DerivedKeyAttestation, InstalledError> {
        match &self.keys {
            Keys::Derived(identity) => Ok(identity.attest_derived_key(MESH_AUTHOR_SALT)?),
            Keys::Custody(_) => Err(InstalledError::NotAttested),
        }
    }

    /// Product-owned locations for one mesh. The caller still supplies its
    /// mesh store and retention policy before anything is opened.
    pub fn paths(&self, mesh_id: [u8; 32]) -> DistilleryPaths {
        DistilleryPaths::for_mesh(&self.data_root, mesh_id)
    }

    /// Bind an installed resident from facts owned by the mesh and device hosts.
    ///
    /// `store` carries mesh retention/admission truth. `host_config` is formed
    /// after receiving this resident's blob space, so the device owner supplies
    /// its own scheduler, resources, conditions, and policy without Distillery
    /// fabricating any of them.
    ///
    /// `accepted` is the opener's rule (D57): the personas whose devices the
    /// mesh admits at its door. This device's own persona is always added
    /// (D65). The mesh is always joined behind that gate.
    pub async fn bind_resident<B, F>(
        self,
        mesh_id: [u8; 32],
        store: MeshStore<B>,
        settings: ResidentSettings,
        accepted: Accepted,
        host_config: F,
    ) -> Result<ResidentAuthority<B>, InstalledError>
    where
        B: Backend + Clone + Send + Sync + 'static,
        F: FnOnce(Arc<crate::mesh_host::TransportBlobSpace>) -> HostConfig,
    {
        self.bind_resident_discovering(
            mesh_id,
            store,
            settings,
            accepted,
            DiscoveryPlan::off(),
            None,
            |space, _transport| host_config(space),
        )
        .await
    }

    /// [`bind_resident`](Self::bind_resident) with peer finding (D62): mDNS
    /// when the plan says so, and each listed peer introduced to the
    /// transport before the mesh joins. `port` fixes the listen port (`None`
    /// or 0: system-chosen); a port in use fails the bind. `host_config` also receives the bound
    /// transport, which a courier needs to fetch over. `accepted` as for
    /// [`bind_resident`](Self::bind_resident).
    #[allow(clippy::too_many_arguments)]
    pub async fn bind_resident_discovering<B, F>(
        self,
        mesh_id: [u8; 32],
        store: MeshStore<B>,
        settings: ResidentSettings,
        accepted: Accepted,
        discovery: DiscoveryPlan,
        port: Option<u16>,
        host_config: F,
    ) -> Result<ResidentAuthority<B>, InstalledError>
    where
        B: Backend + Clone + Send + Sync + 'static,
        F: FnOnce(Arc<crate::mesh_host::TransportBlobSpace>, Arc<IrohTransport>) -> HostConfig,
    {
        // Both keys before anything binds: a locked custody binds nothing.
        // Only custody can wait; a derived key is in process, and a caller
        // inside a `LocalSet` may not leave its thread.
        let key = match &self.keys {
            Keys::Derived(_) => self.transport_identity()?,
            Keys::Custody(_) => blocking(|| self.transport_identity())?,
        };
        let author = self.mesh_author()?;
        let (gate, offer) = self.door(&accepted, settings.redial_ceiling)?;
        let paths = self.paths(mesh_id);
        let storage =
            ResidentStorage::open(paths.blob_store_root(), mesh_id, settings.blob_gc_every).await?;
        let blobs = storage.blobs();
        let carrier = key
            .builder()
            .blobs(&blobs)
            .bind_ips(settings.bind)
            .bind_port(port)
            .bind()
            .await?;
        let mut overlay = IrohOverlay::builder().gossip();
        if discovery.mdns {
            overlay = overlay.mdns(MdnsDiscoveryMode::Active);
        }
        let transport = Arc::new(overlay.mount(Arc::new(carrier)).await?);
        discovery.introduce(&transport, mesh_id).await?;
        let (endpoint, gossip) = transport
            .space_parts()
            .ok_or(InstalledError::MissingGossip)?;
        let synced = SyncedMesh::join_gated(&endpoint, &gossip, store, mesh_id, gate).await?;
        let config = host_config(storage.space(), transport.carrier().clone());
        let host = MeshHost::new(synced, author, config);
        let mut resident = ResidentAuthority::new(host, transport, storage, settings)?;
        // A device in custody presents its documents before it does anything
        // else. One that cannot is closed again, so a later bind starts clean.
        if let Keys::Custody(custody) = &self.keys {
            resident.keep_presence(Presence::new(custody.clone(), offer.unwrap_or_default()));
            if let Err(error) = resident.present_first().await {
                // The close future is not `Send` and this one must stay so:
                // close from a blocking thread.
                let runtime = tokio::runtime::Handle::current();
                let closing = move || runtime.block_on(resident.shutdown());
                let _ = tokio::task::spawn_blocking(closing).await;
                return Err(match error {
                    PresentError::Custody(error) => InstalledError::Custody(error),
                    PresentError::Host(error) => InstalledError::Present(error),
                });
            }
        }
        Ok(resident)
    }
}

/// Failure while opening or binding an installed Distillery authority.
#[derive(Debug, thiserror::Error)]
pub enum InstalledError {
    /// The installed product has not selected a Personae profile yet.
    #[error("Distillery is not configured: select and persist a Personae profile first")]
    Unconfigured,
    /// Product-owned settings failed to load or save.
    #[error(transparent)]
    Settings(#[from] InstalledSettingsError),
    /// Personae could not unlock or load the selected profile.
    #[error(transparent)]
    Personae(#[from] IdentityError),
    /// The p2p transport could not bind.
    #[error(transparent)]
    Transport(#[from] TransportError),
    /// The mesh store or sync lane rejected the join.
    #[error(transparent)]
    Mesh(#[from] mesh::MeshSyncError),
    /// The resident could not open or compose its durable resources.
    #[error(transparent)]
    Resident(#[from] ResidentError),
    /// A resident binding requires a gossip-enabled transport.
    #[error("Distillery installed authority bound without a gossip transport")]
    MissingGossip,
    /// Custody gave no key or document.
    #[error(transparent)]
    Custody(#[from] CustodyError),
    /// A device whose keys are in custody presents documents; it has no
    /// attestation.
    #[error("this device's keys are in custody: it presents documents and has no attestation")]
    NotAttested,
    /// The resident could not present its documents at start.
    #[error("presenting this device's documents: {0}")]
    Present(String),
}

fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

mod door;
#[cfg(test)]
mod tests;

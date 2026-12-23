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

pub const DISTILLERY_MESH_CONTEXT: &str = "distillery.personal-mesh.v1";

pub const DISTILLERY_MESH_SALT: &[u8] = b"distillery-personal-mesh";

const DISTILLERY_DIR: &str = "distillery";
const SETTINGS_FILENAME: &str = "settings.json";
const MESHES_DIR: &str = "meshes";
const MESH_STORE_FILENAME: &str = "mesh.redb";
const BLOB_STORE_DIR: &str = "blobs";

pub fn distillery_settings_path(data_root: &Path) -> PathBuf {
    data_root.join(DISTILLERY_DIR).join(SETTINGS_FILENAME)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InstalledSettings {
    pub profile: String,
}

impl InstalledSettings {
    pub fn new(profile: ProfileId) -> Result<Self, InstalledSettingsError> {
        let settings = Self { profile: profile.0 };
        settings.validate()?;
        Ok(settings)
    }

    pub fn profile_id(&self) -> ProfileId {
        ProfileId(self.profile.clone())
    }

    pub fn validate(&self) -> Result<(), InstalledSettingsError> {
        if self.profile.trim().is_empty() {
            return Err(InstalledSettingsError::InvalidProfile);
        }
        Ok(())
    }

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

#[derive(Debug, thiserror::Error)]
pub enum InstalledSettingsError {
    #[error("Distillery settings at {path}: {message}")]
    File {
        path: String,
        message: String,
    },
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistilleryPaths {
    root: PathBuf,
    mesh_id: [u8; 32],
}

impl DistilleryPaths {
    pub fn for_mesh(data_root: &Path, mesh_id: [u8; 32]) -> Self {
        Self {
            root: data_root
                .join(DISTILLERY_DIR)
                .join(MESHES_DIR)
                .join(hex(mesh_id)),
            mesh_id,
        }
    }

    pub fn mesh_id(&self) -> [u8; 32] {
        self.mesh_id
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn prepare(&self) -> std::io::Result<()> {
        fs::create_dir_all(&self.root)
    }

    pub fn mesh_store_path(&self) -> PathBuf {
        self.root.join(MESH_STORE_FILENAME)
    }

    pub fn blob_store_root(&self) -> PathBuf {
        self.root.join(BLOB_STORE_DIR)
    }
}

pub enum TransportKey {
    Derived(DerivedKeypair),
    Device(DeviceKeypair),
}

impl TransportKey {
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

enum Keys {
    Derived(Arc<dyn IdentityProvider>),
    Custody(Arc<dyn MeshCustody>),
}

pub struct InstalledAuthority {
    data_root: PathBuf,
    settings: InstalledSettings,
    keys: Keys,
    protection: String,
}

impl InstalledAuthority {
    pub fn configure(
        data_root: &Path,
        profile: ProfileId,
    ) -> Result<InstalledSettings, InstalledError> {
        let settings = InstalledSettings::new(profile)?;
        settings.save(data_root)?;
        Ok(settings)
    }

    pub fn release_salts() -> Vec<Vec<u8>> {
        vec![MESH_AUTHOR_SALT.to_vec()]
    }

    pub fn open(
        data_root: &Path,
        identity: Arc<dyn IdentityProvider>,
        protection: impl Into<String>,
    ) -> Result<Self, InstalledError> {
        Self::opened(data_root, Keys::Derived(identity), protection.into())
    }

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

    pub fn data_root(&self) -> &Path {
        &self.data_root
    }

    pub fn settings(&self) -> &InstalledSettings {
        &self.settings
    }

    pub fn profile(&self) -> ProfileId {
        self.settings.profile_id()
    }

    pub fn protection(&self) -> &str {
        &self.protection
    }

    pub fn master_public_key(&self) -> [u8; 32] {
        match &self.keys {
            Keys::Derived(identity) => identity.persona_public_key().to_bytes(),
            Keys::Custody(custody) => custody.master_public_key(),
        }
    }

    pub fn transport_identity(&self) -> Result<TransportKey, InstalledError> {
        match &self.keys {
            Keys::Derived(identity) => Ok(TransportKey::Derived(
                identity.derived_keypair(MESH_AUTHOR_SALT)?,
            )),
            Keys::Custody(custody) => Ok(TransportKey::Device(custody.carrier_keypair()?)),
        }
    }

    pub fn mesh_author(&self) -> Result<MeshAuthor, InstalledError> {
        match &self.keys {
            Keys::Derived(identity) => Ok(MeshAuthor::in_process(
                &identity.derive_keypair(MESH_AUTHOR_SALT)?,
            )),
            Keys::Custody(custody) => Ok(custody_author(custody.clone())?),
        }
    }

    pub fn personal_mesh_id(&self) -> Result<[u8; 32], InstalledError> {
        Ok(mesh::persona_mesh_id(
            DISTILLERY_MESH_CONTEXT,
            &self.master_public_key(),
        ))
    }

    pub fn mesh_author_attestation(&self) -> Result<DerivedKeyAttestation, InstalledError> {
        match &self.keys {
            Keys::Derived(identity) => Ok(identity.attest_derived_key(MESH_AUTHOR_SALT)?),
            Keys::Custody(_) => Err(InstalledError::NotAttested),
        }
    }

    pub fn paths(&self, mesh_id: [u8; 32]) -> DistilleryPaths {
        DistilleryPaths::for_mesh(&self.data_root, mesh_id)
    }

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
        if let Keys::Custody(custody) = &self.keys {
            resident.keep_presence(Presence::new(custody.clone(), offer.unwrap_or_default()));
            if let Err(error) = resident.present_first().await {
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

#[derive(Debug, thiserror::Error)]
pub enum InstalledError {
    #[error("Distillery is not configured: select and persist a Personae profile first")]
    Unconfigured,
    #[error(transparent)]
    Settings(#[from] InstalledSettingsError),
    #[error(transparent)]
    Personae(#[from] IdentityError),
    #[error(transparent)]
    Transport(#[from] TransportError),
    #[error(transparent)]
    Mesh(#[from] mesh::MeshSyncError),
    #[error(transparent)]
    Resident(#[from] ResidentError),
    #[error("Distillery installed authority bound without a gossip transport")]
    MissingGossip,
    #[error(transparent)]
    Custody(#[from] CustodyError),
    #[error("this device's keys are in custody: it presents documents and has no attestation")]
    NotAttested,
    #[error("presenting this device's documents: {0}")]
    Present(String),
}

fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

mod door;
#[cfg(test)]
mod tests;

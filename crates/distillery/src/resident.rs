use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::mesh_custody::MeshCustody;
use crate::mesh_host::{MeshHost, Step, TransportBlobSpace};
use crate::presence::Presence;
use armillary::lifecycle::{CloseAction, CloseFuture, close_all};
use mesh::JobBoard;
use mesh::ingress::{IngressConfig, IngressHandle, IngressStats, RecordIngress};
use muniment::Backend;
use tokio::time::{Instant, MissedTickBehavior, interval, interval_at};
use murm_sync::IrohOverlay;
use transport::{BlobError, BlobStore};

use crate::{Distillery, DistilleryError, MaintenanceReport, RetentionSettings};

mod door;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentSettings {
    pub tick_every: Duration,
    pub maintenance_every: Option<Duration>,
    pub blob_gc_every: Duration,
    pub retention: RetentionSettings,
    pub bind: transport::BindIps,
    pub redial_ceiling: Duration,
}

impl ResidentSettings {
    pub fn validate(&self) -> Result<(), ResidentError> {
        if self.tick_every.is_zero() {
            return Err(ResidentError::InvalidSettings(
                "supervisor tick cadence must be greater than zero",
            ));
        }
        if self.maintenance_every.is_some_and(|every| every.is_zero()) {
            return Err(ResidentError::InvalidSettings(
                "maintenance cadence must be greater than zero when enabled",
            ));
        }
        if self.blob_gc_every.is_zero() {
            return Err(ResidentError::InvalidSettings(
                "blob collection cadence must be greater than zero",
            ));
        }
        Ok(())
    }
}

pub struct ResidentStorage {
    root: PathBuf,
    mesh_id: [u8; 32],
    gc_every: Duration,
    blobs: Arc<BlobStore>,
    space: Arc<TransportBlobSpace>,
}

impl ResidentStorage {
    pub async fn open(
        root: impl AsRef<Path>,
        mesh_id: [u8; 32],
        gc_every: Duration,
    ) -> Result<Self, ResidentError> {
        if gc_every.is_zero() {
            return Err(ResidentError::InvalidSettings(
                "blob collection cadence must be greater than zero",
            ));
        }
        let root = root.as_ref().to_path_buf();
        let blobs = Arc::new(BlobStore::open_collecting(&root, gc_every).await?);
        let space = Arc::new(TransportBlobSpace::for_mesh(blobs.clone(), mesh_id));
        Ok(Self {
            root,
            mesh_id,
            gc_every,
            blobs,
            space,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn mesh_id(&self) -> [u8; 32] {
        self.mesh_id
    }

    pub fn gc_every(&self) -> Duration {
        self.gc_every
    }

    pub fn blobs(&self) -> Arc<BlobStore> {
        self.blobs.clone()
    }

    pub fn space(&self) -> Arc<TransportBlobSpace> {
        self.space.clone()
    }

    async fn shutdown(self) -> Result<(), BlobError> {
        let Self { blobs, space, .. } = self;
        drop(space);
        blobs.shutdown().await
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResidentReceipt {
    Tick {
        steps: Vec<Step>,
    },
    MaintenanceCompleted(Box<MaintenanceReport>),
    MaintenanceIdle,
    MaintenanceFailed {
        error: String,
    },
    DevicePresented,
    PresentFailed {
        error: String,
    },
    DoorActivity {
        refused_at_door: u64,
        closed_by_rejudge: u64,
    },
    SupervisorFailed {
        error: String,
    },
    StopRequested,
}

#[derive(Debug, thiserror::Error)]
pub enum ResidentError {
    #[error("resident ingress: {0}")]
    InvalidIngress(String),
    #[error("resident settings: {0}")]
    InvalidSettings(&'static str),
    #[error("resident storage belongs to another mesh")]
    MeshMismatch,
    #[error("resident settings name another blob collection cadence than the open store")]
    StorageCadenceMismatch,
    #[error(transparent)]
    Authority(#[from] DistilleryError),
    #[error(transparent)]
    Storage(#[from] BlobError),
    #[error(
        "resident shutdown failed (transport: {transport:?}, authority: {authority:?}, blob store: {storage:?})"
    )]
    Shutdown {
        transport: Option<String>,
        authority: Option<String>,
        storage: Option<String>,
    },
}

pub struct ResidentAuthority<B: Backend + Clone + Send + Sync + 'static> {
    authority: Distillery<B>,
    transport: Arc<IrohOverlay>,
    storage: ResidentStorage,
    settings: ResidentSettings,
    ingress: Option<IngressHandle<B>>,
    presence: Option<Presence>,
    door: door::DoorSeen,
    #[cfg(feature = "inference-stages")]
    stages: Vec<Arc<crate::inference_stage::StageService>>,
}

impl<B: Backend + Clone + Send + Sync + 'static> ResidentAuthority<B> {
    pub fn new(
        host: MeshHost<B>,
        transport: Arc<IrohOverlay>,
        storage: ResidentStorage,
        settings: ResidentSettings,
    ) -> Result<Self, ResidentError> {
        settings.validate()?;
        if host.synced().mesh_id() != storage.mesh_id() {
            return Err(ResidentError::MeshMismatch);
        }
        if settings.blob_gc_every != storage.gc_every() {
            return Err(ResidentError::StorageCadenceMismatch);
        }
        let authority = Distillery::new(host, storage.space(), settings.retention);
        Ok(Self {
            authority,
            transport,
            storage,
            settings,
            ingress: None,
            presence: None,
            door: door::DoorSeen::default(),
            #[cfg(feature = "inference-stages")]
            stages: Vec::new(),
        })
    }

    pub fn set_presence(&mut self, custody: Arc<dyn MeshCustody>) {
        self.keep_presence(Presence::new(custody, Default::default()));
    }

    pub(crate) fn keep_presence(&mut self, presence: Presence) {
        self.presence = Some(presence);
    }

    pub(crate) async fn present_first(&mut self) -> Result<(), crate::presence::PresentError> {
        match self.presence.as_mut() {
            Some(presence) => presence.refresh(self.authority.host()).await.map(|_| ()),
            None => Ok(()),
        }
    }

    pub async fn present_if_changed(&mut self) -> Result<bool, String> {
        match self.presence.as_mut() {
            Some(presence) => presence
                .refresh(self.authority.host())
                .await
                .map_err(|error| error.to_string()),
            None => Ok(false),
        }
    }

    pub fn settings(&self) -> ResidentSettings {
        self.settings
    }

    pub fn authority(&self) -> &Distillery<B> {
        &self.authority
    }

    pub fn authority_mut(&mut self) -> &mut Distillery<B> {
        &mut self.authority
    }

    pub fn transport(&self) -> &Arc<IrohOverlay> {
        &self.transport
    }

    #[cfg(feature = "inference-stages")]
    pub async fn enable_inference_stages(
        &mut self,
        clock: Arc<dyn crate::mesh_host::Clock>,
        policy: mesh::LeasePolicy,
        settings: crate::inference_stage::StageSettings,
        factory: Arc<crate::inference_stage::StageFactory>,
        readers: Arc<crate::inference_stage::StageReaders>,
    ) -> Result<Arc<crate::inference_stage::StageService>, String> {
        if !self.stages.is_empty() {
            return Err("this resident already has a stage service".into());
        }
        if settings.requires.memory_mib > self.authority.host().facts().memory_mib {
            return Err("stage offer exceeds the resident's composed host facts".into());
        }
        let service = crate::inference_stage::StageService::mount(
            self.transport.carrier().clone(),
            self.storage.mesh_id(),
            self.authority.host().me(),
            clock,
            policy,
            settings,
            factory,
            readers,
        )
        .await?;
        if let Err(error) = self
            .authority
            .host_mut()
            .register_resource(service.resource())
        {
            service.shutdown().await?;
            return Err(error.to_string());
        }
        service.refresh(self.authority.board().await.map_err(|e| e.to_string())?);
        self.authority.attach_remote_sessions(service.clone());
        self.stages.push(service.clone());
        Ok(service)
    }

    #[cfg(feature = "inference-stages")]
    pub fn inference_stage_services(&self) -> Vec<Arc<crate::inference_stage::StageService>> {
        self.stages.clone()
    }

    pub async fn enable_record_ingress(
        &mut self,
        config: IngressConfig,
    ) -> Result<(), ResidentError> {
        if self.ingress.is_some() {
            return Err(ResidentError::InvalidSettings(
                "record ingress already mounted",
            ));
        }
        let store = self.authority.host().synced().store().clone();
        let mesh = self.authority.host().synced().mesh_id();
        let service = RecordIngress::new(store, mesh, config)
            .map_err(|e| ResidentError::InvalidIngress(e.to_string()))?;
        self.ingress = Some(
            service
                .mount(self.transport.carrier().clone())
                .await
                .map_err(|e| ResidentError::InvalidIngress(e.to_string()))?,
        );
        Ok(())
    }

    pub fn record_ingress_stats(&self) -> Option<IngressStats> {
        self.ingress.as_ref().map(|h| h.service().stats())
    }

    pub fn storage(&self) -> &ResidentStorage {
        &self.storage
    }

    pub async fn run_until<S, O>(
        &mut self,
        shutdown: S,
        mut observe: O,
    ) -> Result<(), ResidentError>
    where
        S: Future<Output = ()>,
        O: FnMut(ResidentReceipt),
    {
        self.run_until_with_board(shutdown, |receipt, _board| observe(receipt))
            .await
    }

    pub async fn run_until_with_board<S, O>(
        &mut self,
        shutdown: S,
        mut observe: O,
    ) -> Result<(), ResidentError>
    where
        S: Future<Output = ()>,
        O: FnMut(ResidentReceipt, JobBoard),
    {
        let mut shutdown = Box::pin(shutdown);
        let mut ticks = interval(self.settings.tick_every);
        ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
        let mut maintenance = self.settings.maintenance_every.map(|every| {
            let mut interval = interval_at(Instant::now() + every, every);
            interval.set_missed_tick_behavior(MissedTickBehavior::Skip);
            interval
        });

        loop {
            tokio::select! {
                biased;
                _ = &mut shutdown => {
                    observe(ResidentReceipt::StopRequested, self.authority.board().await?);
                    return Ok(());
                }
                _ = ticks.tick() => {
                    match self.authority.tick().await {
                        Ok(steps) => {
                            let board = self.authority.board().await?;
                            observe(ResidentReceipt::Tick { steps }, board);
                        }
                        Err(error) => {
                            observe(ResidentReceipt::SupervisorFailed {
                                error: error.to_string(),
                            }, self.authority.board().await?);
                            return Err(error.into());
                        }
                    }
                }
                _ = async {
                    match maintenance.as_mut() {
                        Some(interval) => {
                            interval.tick().await;
                        }
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    let receipt = match self.authority.maintain_if_advanced().await {
                        Ok(Some(report)) => {
                            ResidentReceipt::MaintenanceCompleted(Box::new(report))
                        }
                        Ok(None) => ResidentReceipt::MaintenanceIdle,
                        Err(error) => ResidentReceipt::MaintenanceFailed {
                            error: error.to_string(),
                        },
                    };
                    observe(receipt, self.authority.board().await?);
                    for receipt in self.after_maintenance().await {
                        observe(receipt, self.authority.board().await?);
                    }
                }
            }
        }
    }

    pub async fn shutdown(self) -> Result<(), ResidentError> {
        let Self {
            authority,
            transport,
            storage,
            ingress,
            #[cfg(feature = "inference-stages")]
            stages,
            ..
        } = self;
        let report = close_all(vec![
            #[cfg(feature = "inference-stages")]
            (
                "inference-stages",
                Box::new(move || {
                    Box::pin(async move {
                        let mut errors = Vec::new();
                        for service in stages {
                            if let Err(error) = service.shutdown().await {
                                errors.push(error);
                            }
                        }
                        if errors.is_empty() {
                            Ok(())
                        } else {
                            Err(errors.join("; "))
                        }
                    }) as CloseFuture<'static>
                }) as CloseAction<'static>,
            ),
            (
                "transport",
                Box::new(move || {
                    Box::pin(async move {
                        let ingress_error = match ingress {
                            Some(handle) => handle.shutdown().await.err().map(|e| e.to_string()),
                            None => None,
                        };
                        let transport_error = transport.close().await.err().map(|e| e.to_string());
                        match (ingress_error, transport_error) {
                            (None, None) => Ok(()),
                            (a, b) => Err(format!("ingress: {a:?}; transport: {b:?}")),
                        }
                    }) as CloseFuture<'static>
                }) as CloseAction<'static>,
            ),
            (
                "authority",
                Box::new(move || {
                    Box::pin(async move {
                        authority
                            .shutdown()
                            .await
                            .map_err(|error| error.to_string())
                    }) as CloseFuture<'static>
                }) as CloseAction<'static>,
            ),
            (
                "storage",
                Box::new(move || {
                    Box::pin(
                        async move { storage.shutdown().await.map_err(|error| error.to_string()) },
                    ) as CloseFuture<'static>
                }) as CloseAction<'static>,
            ),
        ])
        .await;
        let transport_error = report.failure("transport").map(str::to_owned);
        let mut authority_error = report.failure("authority").map(str::to_owned);
        #[cfg(feature = "inference-stages")]
        if let Some(error) = report.failure("inference-stages") {
            authority_error = Some(format!(
                "stage shutdown: {error}; host: {authority_error:?}"
            ));
        }
        let storage_error = report.failure("storage").map(str::to_owned);
        if transport_error.is_none() && authority_error.is_none() && storage_error.is_none() {
            Ok(())
        } else {
            Err(ResidentError::Shutdown {
                transport: transport_error,
                authority: authority_error,
                storage: storage_error,
            })
        }
    }
}

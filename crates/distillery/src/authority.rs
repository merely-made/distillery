use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use crate::mesh_host::{HostError, MeshHost, Step, TransportBlobSpace};
use mesh::JobBoard;
use mesh::{BlobRef, MeshStoreError, RetentionCheckpoint, RetentionEffect};
use muniment::Backend;

type CustodyFuture<'a> = Pin<Box<dyn Future<Output = Result<u64, String>> + Send + 'a>>;

pub trait BlobCustody: Send + Sync {
    fn collect<'a>(&'a self, blobs: &'a [BlobRef]) -> CustodyFuture<'a>;
}

impl BlobCustody for TransportBlobSpace {
    fn collect<'a>(&'a self, blobs: &'a [BlobRef]) -> CustodyFuture<'a> {
        Box::pin(async move { self.release(blobs).await.map_err(|error| error.to_string()) })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RetentionSettings {
    pub collect_after_checkpoint: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaintenanceReport {
    pub checkpoint: RetentionCheckpoint,
    pub candidates: u64,
    pub collected: u64,
    pub effects: Vec<RetentionEffect>,
}

#[derive(Debug, thiserror::Error)]
pub enum DistilleryError {
    #[error(transparent)]
    Host(#[from] HostError),
    #[error(transparent)]
    Store(#[from] MeshStoreError),
    #[error("blob custody: {0}")]
    Custody(String),
}

#[cfg(any(feature = "remote", feature = "inference-stages"))]
pub trait RemoteSessionProjection: Send + Sync {
    fn refresh(&self, board: JobBoard);
}

pub struct Distillery<B: Backend + Clone + Send + Sync + 'static> {
    host: MeshHost<B>,
    custody: Arc<dyn BlobCustody>,
    retention: RetentionSettings,
    #[cfg(any(feature = "remote", feature = "inference-stages"))]
    remote: Vec<Arc<dyn RemoteSessionProjection>>,
    #[cfg(feature = "inference-stages")]
    stage_planner: Option<Arc<crate::inference_stage::automatic::StagePlanner>>,
}

impl<B: Backend + Clone + Send + Sync + 'static> Distillery<B> {
    pub fn new(
        host: MeshHost<B>,
        custody: Arc<dyn BlobCustody>,
        retention: RetentionSettings,
    ) -> Self {
        Self {
            host,
            custody,
            retention,
            #[cfg(any(feature = "remote", feature = "inference-stages"))]
            remote: Vec::new(),
            #[cfg(feature = "inference-stages")]
            stage_planner: None,
        }
    }

    #[cfg(any(feature = "remote", feature = "inference-stages"))]
    pub fn attach_remote_sessions(&mut self, remote: Arc<dyn RemoteSessionProjection>) {
        self.remote.push(remote);
    }

    #[cfg(feature = "inference-stages")]
    pub fn attach_stage_planner(
        &mut self,
        planner: Arc<crate::inference_stage::automatic::StagePlanner>,
    ) -> Result<(), String> {
        if self.stage_planner.is_some() {
            return Err("stage planner already attached".into());
        }
        self.remote.push(planner.clone());
        self.stage_planner = Some(planner);
        Ok(())
    }

    #[cfg(feature = "inference-stages")]
    pub fn stage_planner(&self) -> Option<&Arc<crate::inference_stage::automatic::StagePlanner>> {
        self.stage_planner.as_ref()
    }

    pub async fn tick(&mut self) -> Result<Vec<Step>, DistilleryError> {
        #[cfg(any(feature = "remote", feature = "inference-stages"))]
        self.refresh_remote().await?;
        #[cfg(feature = "inference-stages")]
        if let Some(planner) = &self.stage_planner {
            planner.drive_posts(&self.host).await;
        }
        let steps = self.host.tick().await?;
        #[cfg(any(feature = "remote", feature = "inference-stages"))]
        self.refresh_remote().await?;
        Ok(steps)
    }

    pub async fn board(&self) -> Result<JobBoard, DistilleryError> {
        Ok(self.host.synced().board().await?)
    }

    #[cfg(any(feature = "remote", feature = "inference-stages"))]
    async fn refresh_remote(&self) -> Result<(), DistilleryError> {
        if !self.remote.is_empty() {
            let board = self.host.synced().board().await?;
            for remote in &self.remote {
                remote.refresh(board.clone());
            }
        }
        Ok(())
    }

    pub fn host(&self) -> &MeshHost<B> {
        &self.host
    }

    pub fn host_mut(&mut self) -> &mut MeshHost<B> {
        &mut self.host
    }

    pub fn retention(&self) -> RetentionSettings {
        self.retention
    }

    pub fn set_retention(&mut self, retention: RetentionSettings) {
        self.retention = retention;
    }

    pub async fn shutdown(self) -> Result<(), DistilleryError> {
        self.host.shutdown().await?;
        Ok(())
    }

    pub async fn maintain(&self) -> Result<MaintenanceReport, DistilleryError> {
        let checkpoint = self.host.checkpoint().await?;
        self.finish_maintenance(checkpoint).await
    }

    pub async fn maintain_if_advanced(&self) -> Result<Option<MaintenanceReport>, DistilleryError> {
        let Some(checkpoint) = self.host.checkpoint_if_advanced().await? else {
            return Ok(None);
        };
        self.finish_maintenance(checkpoint).await.map(Some)
    }

    async fn finish_maintenance(
        &self,
        checkpoint: RetentionCheckpoint,
    ) -> Result<MaintenanceReport, DistilleryError> {
        let synced = self.host.synced();
        let blobs = synced.store().collectable_blobs(synced.mesh_id()).await?;
        let collected = if self.retention.collect_after_checkpoint {
            self.custody
                .collect(&blobs)
                .await
                .map_err(DistilleryError::Custody)?
        } else {
            0
        };
        let effects = (collected != 0)
            .then_some(RetentionEffect::BlobCollected { count: collected })
            .into_iter()
            .collect();

        Ok(MaintenanceReport {
            checkpoint,
            candidates: blobs.len() as u64,
            collected,
            effects,
        })
    }
}

use std::sync::{Arc, OnceLock, Weak};

mod follow;

use muniment::Backend;
use murm_sync::{DocumentGate, JoinedSpace, SpaceGate, SyncHooksList};
use murm_sync::{PeerSource, SpaceHost};
use p2panda_core::{Operation, Topic, VerifyingKey};

use crate::author::{MeshAuthor, SigningRefusal};
use crate::board::JobBoard;
use crate::gate::{feed, feed_board};
use crate::retention::RetentionCheckpoint;
use crate::store::{MeshStore, MeshStoreError};
use crate::watch::{Heard, Watch, Watcher};
use crate::wire::{MeshEvent, MeshExt, MeshLogId, to_operation, to_prune_operation};
use crate::writers::Writers;
use follow::Followers;

pub use murm_sync::{SyncRound, SyncStatus};

#[derive(Debug, thiserror::Error)]
pub enum MeshSyncError {
    #[error("mesh sync: {0}")]
    Backend(String),
    #[error(transparent)]
    Store(#[from] MeshStoreError),
    #[error("mesh author: {0}")]
    Signing(#[from] SigningRefusal),
}

pub struct SyncedMesh<B: Backend + Clone + Send + 'static> {
    store: MeshStore<B>,
    mesh_id: [u8; 32],
    joined: Arc<JoinedSpace<MeshExt>>,
    gate: Option<Arc<DocumentGate>>,
    writers: Writers,
    followers: Followers,
    watch: Watch,
}

type SpaceCell = Arc<OnceLock<Weak<JoinedSpace<MeshExt>>>>;

impl<B: Backend + Clone + Send + Sync + 'static> SyncedMesh<B> {
    pub async fn join(
        host: &SpaceHost,
        peers: &impl PeerSource,
        store: MeshStore<B>,
        mesh_id: [u8; 32],
    ) -> Result<Self, MeshSyncError> {
        let writers = Writers::from_board(&store.board(mesh_id).await?);
        let watch = store
            .watchers
            .watch(mesh_id, watcher(writers.clone(), None));
        let accept_store = store.clone();
        let joined = JoinedSpace::join::<_, MeshLogId, _, _>(
            host,
            peers,
            stickleback::lane_id("mesh/v1", mesh_id),
            store.sync_store(),
            mesh_id,
            move |op: Operation<MeshExt>| {
                let store = accept_store.clone();
                async move { matches!(store.accept(mesh_id, &op).await, Ok(true)) }
            },
        )
        .await
        .map_err(|e| MeshSyncError::Backend(e.to_string()))?;

        Ok(Self {
            store,
            mesh_id,
            joined: Arc::new(joined),
            gate: None,
            writers,
            followers: Followers::default(),
            watch,
        })
    }

    pub async fn join_gated(
        host: &SpaceHost,
        peers: &impl PeerSource,
        store: MeshStore<B>,
        mesh_id: [u8; 32],
        gate: Arc<DocumentGate>,
    ) -> Result<Self, MeshSyncError> {
        let board = store.board(mesh_id).await?;
        feed_board(&gate, &board);
        let writers = Writers::from_board(&board);
        let (space, followers): (SpaceCell, Followers) = Default::default();
        let judged = (gate.clone(), space.clone(), followers.clone());
        let watch = store
            .watchers
            .watch(mesh_id, watcher(writers.clone(), Some(judged)));
        let accept_store = store.clone();
        let joined = JoinedSpace::join_gated::<_, MeshLogId, _, _, _>(
            host,
            peers,
            stickleback::lane_id("mesh/v1", mesh_id),
            store.sync_store(),
            mesh_id,
            move |op: Operation<MeshExt>| {
                let store = accept_store.clone();
                async move { matches!(store.accept(mesh_id, &op).await, Ok(true)) }
            },
            SyncHooksList::<Topic>::new(),
            gate.clone() as Arc<dyn SpaceGate>,
        )
        .await
        .map_err(|e| MeshSyncError::Backend(e.to_string()))?;
        let joined = Arc::new(joined);
        let _ = space.set(Arc::downgrade(&joined));
        joined.rejudge();
        Ok(Self {
            store,
            mesh_id,
            joined,
            gate: Some(gate),
            writers,
            followers,
            watch,
        })
    }

    pub fn gate(&self) -> Option<&Arc<DocumentGate>> {
        self.gate.as_ref()
    }

    pub fn writers(&self) -> Writers {
        self.writers.clone()
    }

    pub fn follow(&self, follower: impl Fn() -> bool + Send + Sync + 'static) {
        self.followers.add(follower);
    }

    pub fn rejudge(&self) {
        self.joined.rejudge();
        self.followers.tell();
    }

    pub fn store(&self) -> &MeshStore<B> {
        &self.store
    }

    pub fn mesh_id(&self) -> [u8; 32] {
        self.mesh_id
    }

    pub async fn author(
        &self,
        author: &MeshAuthor,
        event: &MeshEvent,
    ) -> Result<Operation<MeshExt>, MeshSyncError> {
        self.author_event(author, event, false).await
    }

    async fn author_event(
        &self,
        author: &MeshAuthor,
        event: &MeshEvent,
        prune: bool,
    ) -> Result<Operation<MeshExt>, MeshSyncError> {
        let writer = VerifyingKey::from_bytes(&author.public_key())
            .map_err(|_| SigningRefusal::InvalidWriter)?;
        let latest = self.store.latest_in(&writer, event.log_id()).await?;
        let (seq_num, backlink) = match latest {
            Some(prev) => (prev.header.seq_num + 1, Some(*prev.hash.as_bytes())),
            None => (0, None),
        };
        let op = if prune {
            let MeshEvent::HistoryPruned { checkpoint, at_ms } = event else {
                return Err(MeshSyncError::Backend(
                    "only a history-pruned event can request prefix pruning".into(),
                ));
            };
            to_prune_operation(
                author,
                self.mesh_id,
                *checkpoint,
                *at_ms,
                seq_num,
                backlink,
            )?
        } else {
            to_operation(author, self.mesh_id, event, seq_num, backlink)?
        };
        if !self.store.accept(self.mesh_id, &op).await? {
            return Err(MeshSyncError::Backend(
                "authored operation was already present".into(),
            ));
        }
        self.joined
            .publish(op.clone())
            .map_err(|e| MeshSyncError::Backend(e.to_string()))?;
        Ok(op)
    }

    pub async fn checkpoint(
        &self,
        author: &MeshAuthor,
        at_ms: u64,
    ) -> Result<(Operation<MeshExt>, RetentionCheckpoint), MeshSyncError> {
        let checkpoint = self.store.build_checkpoint(self.mesh_id, at_ms).await?;
        let operation = self
            .author_event(
                author,
                &MeshEvent::RetentionCheckpoint {
                    checkpoint: Box::new(checkpoint.clone()),
                },
                false,
            )
            .await?;
        Ok((operation, checkpoint))
    }

    pub async fn prune_history(
        &self,
        author: &MeshAuthor,
        at_ms: u64,
    ) -> Result<Operation<MeshExt>, MeshSyncError> {
        let checkpoint = self
            .store
            .latest_checkpoint(self.mesh_id)
            .await?
            .ok_or_else(|| MeshSyncError::Backend("no accepted retention checkpoint".into()))?;
        self.author_event(
            author,
            &MeshEvent::HistoryPruned {
                checkpoint: checkpoint.operation,
                at_ms,
            },
            true,
        )
        .await
    }

    pub async fn board(&self) -> Result<JobBoard, MeshStoreError> {
        self.store.board(self.mesh_id).await
    }

    pub fn sync_status(&self) -> SyncStatus {
        self.joined.sync_status()
    }

    pub async fn resync(&self) -> Result<SyncRound, MeshSyncError> {
        Ok(self.joined.resync().await)
    }

    pub async fn leave(self) -> Result<(), MeshSyncError> {
        drop(self.watch);
        let mut joined = self.joined;
        let joined = loop {
            match Arc::try_unwrap(joined) {
                Ok(space) => break space,
                Err(shared) => {
                    joined = shared;
                    tokio::task::yield_now().await;
                },
            }
        };
        joined
            .leave_and_wait()
            .await
            .map_err(|error| MeshSyncError::Backend(error.to_string()))
    }
}

fn watcher<B>(
    writers: Writers,
    judged: Option<(Arc<DocumentGate>, SpaceCell, Followers)>,
) -> Watcher<B>
where
    B: Backend + Clone + Send + Sync + 'static,
{
    Arc::new(move |store: &MeshStore<B>, op: &Operation<MeshExt>| {
        if let Some((gate, space, followers)) = &judged
            && feed(gate, op)
            && let Some(joined) = space.get().and_then(Weak::upgrade)
        {
            joined.rejudge();
            followers.tell();
        }
        if !writers.moved_by(op) {
            return None;
        }
        let (writers, store) = (writers.clone(), store.clone());
        let mesh_id = op.header.extensions.mesh_id;
        let refold: Heard = Box::pin(async move {
            let _ = writers.refold(&store, mesh_id).await;
        });
        Some(refold)
    })
}

#[cfg(test)]
mod tests;

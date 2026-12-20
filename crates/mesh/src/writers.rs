use std::sync::{Arc, PoisonError, RwLock};

use muniment::Backend;
use p2panda_core::Operation;
use tokio::sync::watch;

use crate::board::JobBoard;
use crate::directory::DeviceDirectory;
use crate::store::{MeshStore, MeshStoreError};
use crate::wire::{MeshEvent, MeshExt, from_operation};

#[derive(Clone)]
pub struct Writers {
    inner: Arc<Inner>,
}

struct Inner {
    directory: RwLock<Arc<DeviceDirectory>>,
    folding: tokio::sync::Mutex<()>,
    changes: watch::Sender<u64>,
}

impl Default for Writers {
    fn default() -> Self {
        Self::new(DeviceDirectory::default())
    }
}

impl std::fmt::Debug for Writers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Writers")
            .field("known", &self.current().len())
            .finish_non_exhaustive()
    }
}

impl Writers {
    pub fn new(directory: DeviceDirectory) -> Self {
        Self {
            inner: Arc::new(Inner {
                directory: RwLock::new(Arc::new(directory)),
                folding: tokio::sync::Mutex::new(()),
                changes: watch::channel(0).0,
            }),
        }
    }

    pub fn from_board(board: &JobBoard) -> Self {
        Self::new(board.devices().clone())
    }

    pub fn persona_of(&self, author: &[u8; 32]) -> Option<[u8; 32]> {
        self.current().master_of(author)
    }

    pub fn current(&self) -> Arc<DeviceDirectory> {
        self.inner
            .directory
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn changes(&self) -> watch::Receiver<u64> {
        self.inner.changes.subscribe()
    }

    pub(crate) fn moved_by(&self, op: &Operation<MeshExt>) -> bool {
        let Ok((_, event)) = from_operation(op) else {
            return false;
        };
        match event {
            MeshEvent::DeviceAttested { .. }
            | MeshEvent::DevicePresented { .. }
            | MeshEvent::RetentionCheckpoint { .. }
            | MeshEvent::HistoryPruned { .. } => true,
            _ => op.header.extensions.persona.is_some_and(|persona| {
                !self
                    .current()
                    .names(op.header.verifying_key.as_bytes(), &persona)
            }),
        }
    }

    pub async fn refold<B: Backend + Clone>(
        &self,
        store: &MeshStore<B>,
        mesh_id: [u8; 32],
    ) -> Result<(), MeshStoreError> {
        let _one = self.inner.folding.lock().await;
        let board = store.board(mesh_id).await?;
        self.replace(board.devices().clone());
        Ok(())
    }

    fn replace(&self, directory: DeviceDirectory) {
        let mut held = self
            .inner
            .directory
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if **held == directory {
            return;
        }
        *held = Arc::new(directory);
        drop(held);
        self.inner.changes.send_modify(|count| *count += 1);
    }
}

#[cfg(test)]
mod tests;

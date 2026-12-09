// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The mesh board's directory, kept in hand (persona document D68).
//!
//! [`Writers`] answers which persona is behind an author key without
//! folding the board. It holds the directory of the board's last fold,
//! and is folded again when the store accepts an operation that can change
//! it. It equals the board's directory by construction, since it is that
//! directory; it may lag the store by the fold in flight.

use std::sync::{Arc, PoisonError, RwLock};

use muniment::Backend;
use p2panda_core::Operation;
use tokio::sync::watch;

use crate::board::JobBoard;
use crate::directory::DeviceDirectory;
use crate::store::{MeshStore, MeshStoreError};
use crate::wire::{MeshEvent, MeshExt, from_operation};

/// Who writes for which persona, as of the board's last fold. Clones share
/// one directory.
#[derive(Clone)]
pub struct Writers {
    inner: Arc<Inner>,
}

struct Inner {
    directory: RwLock<Arc<DeviceDirectory>>,
    /// One fold at a time, so an older fold never replaces a newer one.
    folding: tokio::sync::Mutex<()>,
    /// Counts the changes.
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
    /// Writers as `directory` says.
    pub fn new(directory: DeviceDirectory) -> Self {
        Self {
            inner: Arc::new(Inner {
                directory: RwLock::new(Arc::new(directory)),
                folding: tokio::sync::Mutex::new(()),
                changes: watch::channel(0).0,
            }),
        }
    }

    /// Writers as `board`'s directory says.
    pub fn from_board(board: &JobBoard) -> Self {
        Self::new(board.devices().clone())
    }

    /// The persona master key behind `author`, as
    /// [`DeviceDirectory::master_of`] answers: attested and listed alike.
    pub fn persona_of(&self, author: &[u8; 32]) -> Option<[u8; 32]> {
        self.current().master_of(author)
    }

    /// The directory as it stands.
    pub fn current(&self) -> Arc<DeviceDirectory> {
        self.inner
            .directory
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// A receiver that wakes each time the directory changes.
    pub fn changes(&self) -> watch::Receiver<u64> {
        self.inner.changes.subscribe()
    }

    /// Whether `op` can change the directory: an attestation, presented
    /// documents, an author naming a persona it had not named, or a
    /// checkpoint or prune that moves where the fold starts.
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

    /// Fold `store`'s board for `mesh_id` and take its directory.
    ///
    /// # Errors
    ///
    /// The store's, when the fold cannot read it; the directory stands.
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

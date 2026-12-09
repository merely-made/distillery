// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Mesh sync over space sync — the personal space's job log, replicated.
//!
//! [`SyncedMesh`] runs the offline-catch-up + live lane for one mesh's job
//! log: a `space sync` (RBSR) session over the [`MeshStore`], reconciling
//! operations a device missed while away and passing each received operation
//! through the shared policy-before-insert processor. Where a receive-only
//! consumer just folds, a mesh peer also *speaks*:
//! [`author`](SyncedMesh::author) signs an event at the device's next log
//! position, passes it through that same processor, and pushes a newly inserted
//! operation onto the live lane so connected peers see it now. RBSR covers
//! whoever was away.
//!
//! The join ceremony and drain (session + live lane + loop, the
//! [`SyncStatus`] counters, `resync`, the task lifetimes) are
//! [`murm_sync::JoinedSpace`], shared with murm's cabal sync. This
//! module keeps only the mesh-specific parts: the domain admission policy and
//! addressed-mesh guard, the authoring path, and the [`JobBoard`] fold.
//!
//! It is **endpoint-decoupled**: `join` takes the overlay's
//! [`SpaceHost`] and a [`PeerSource`] (the host pulls them from its
//! `IrohOverlay` via `space_parts`), so the lib never builds a transport.
//! The mesh id is the space sync topic (and the operation's signed addressing
//! extension), so a session syncs exactly that mesh's log.
//!
//! [`join_gated`](SyncedMesh::join_gated) joins behind a gate (persona
//! document D57): only a peer the gate admits gets a session. Each
//! presenting operation the store accepts, by whatever path (D70), feeds
//! the gate, and a newer document judges the live sessions again (D67),
//! the mesh's and its followers'.
//!
//! Either join keeps the board's directory in hand as [`Writers`] (D68),
//! folded again when the store accepts an operation that can change it.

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

// The shared drain's status + checkpoint types are re-exported so the mesh
// public surface (`mesh::SyncStatus` / `mesh::SyncRound`) stays stable.
pub use murm_sync::{SyncRound, SyncStatus};

/// A mesh sync failure (space sync session setup, publish, or the store).
#[derive(Debug, thiserror::Error)]
pub enum MeshSyncError {
    #[error("mesh sync: {0}")]
    Backend(String),
    #[error(transparent)]
    Store(#[from] MeshStoreError),
    /// The author's signer made no signature; nothing was stored or published.
    #[error("mesh author: {0}")]
    Signing(#[from] SigningRefusal),
}

/// A device joined to a mesh's space sync session.
///
/// Holds the store, the live publish lane, the session (kept alive), and the
/// shared [`JoinedSpace`] draining reconciled operations into the store.
/// Dropping it stops the drain and ends the session.
pub struct SyncedMesh<B: Backend + Clone + Send + 'static> {
    store: MeshStore<B>,
    mesh_id: [u8; 32],
    /// The joined space sync session (session + live lane + drain, drop-ordered):
    /// reconciled operations flow through the `accept` closure below into the
    /// store, and authored operations publish onto the live lane.
    joined: Arc<JoinedSpace<MeshExt>>,
    /// The gate a gated join runs at each session's door.
    gate: Option<Arc<DocumentGate>>,
    /// The board's directory, kept in hand.
    writers: Writers,
    /// Lanes that judge their sessions again when this one does.
    followers: Followers,
    /// The store's watcher for this mesh; dropping it stops the watching.
    watch: Watch,
}

/// The joined space, for the drain to judge sessions again once it exists.
type SpaceCell = Arc<OnceLock<Weak<JoinedSpace<MeshExt>>>>;

impl<B: Backend + Clone + Send + Sync + 'static> SyncedMesh<B> {
    /// Join a mesh's space sync session over `store`, driven by the host's
    /// `host` and `peers` (from its overlay's `space_parts`).
    ///
    /// Spawns a background task that reconciles the mesh's log and drains
    /// each received operation into the store (verifying the signature and
    /// the addressed mesh, idempotent on the hash). The session syncs the
    /// topic `Topic::from(mesh_id)` in live mode.
    pub async fn join(
        host: &SpaceHost,
        peers: &impl PeerSource,
        store: MeshStore<B>,
        mesh_id: [u8; 32],
    ) -> Result<Self, MeshSyncError> {
        // Remote receipt and local authoring use the same shared processor.
        // `accept` counts an operation only when policy admits it and the atomic
        // indexed write reports it as new.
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

    /// [`join`](Self::join) behind `gate` (persona document D57): each
    /// session presents at the door before it carries an operation, and a
    /// peer the gate does not admit gets none. Build the gate with
    /// [`mesh_gate`](crate::gate::mesh_gate).
    ///
    /// The gate first takes every document the store's board holds, so a
    /// restarted host knows the newest it has seen. After that, each
    /// presenting operation the store accepts feeds it, whatever path
    /// brought it (D70), and one that was newer judges the live sessions
    /// again at once, this mesh's and its followers' (D67).
    ///
    /// A gated mesh is named on the wire apart from an ungated one with the
    /// same id: a gated end and an ungated end never meet.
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
        // Anything fed before the cell was set is judged now.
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

    /// The gate this mesh was joined behind, if any.
    pub fn gate(&self) -> Option<&Arc<DocumentGate>> {
        self.gate.as_ref()
    }

    /// Who writes for which persona, as the board's directory says (D68).
    pub fn writers(&self) -> Writers {
        self.writers.clone()
    }

    /// Call `follower` each time this mesh judges its sessions again, so a
    /// lane joined behind the same gate judges its own (D67, D70). It is
    /// kept while it answers `true`.
    pub fn follow(&self, follower: impl Fn() -> bool + Send + Sync + 'static) {
        self.followers.add(follower);
    }

    /// Judge every live session again, closing each whose peer the gate no
    /// longer admits, and tell the followers. Run it after changing the
    /// opener's [`Accepted`](crate::gate::Accepted) set. Nothing for an
    /// ungated mesh beyond its followers.
    pub fn rejudge(&self) {
        self.joined.rejudge();
        self.followers.tell();
    }

    /// The mesh's operation store.
    pub fn store(&self) -> &MeshStore<B> {
        &self.store
    }

    /// The mesh this session syncs.
    pub fn mesh_id(&self) -> [u8; 32] {
        self.mesh_id
    }

    /// Sign `event` at `author`'s next log position, persist it, and push it
    /// onto the live lane. Returns the operation (its hash is the job id when
    /// the event is a `JobPosted`).
    ///
    /// One authoring path per device key: concurrent `author` calls with the
    /// same author would race the log position (each device has its own
    /// author key, persona document D4). M1 hosts (the peer bin, the
    /// P6 actor) drive one job loop per device, which satisfies this by
    /// construction.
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
        // The store's watcher fed the gate as it accepted: a newer document
        // of our own has closed what it drops before anything else is sent.
        self.joined
            .publish(op.clone())
            .map_err(|e| MeshSyncError::Backend(e.to_string()))?;
        Ok(op)
    }

    /// Author an owner checkpoint from the current board and event-log frontier.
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

    /// Prune this author's event-log prefix beneath the latest checkpoint.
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

    /// Fold the synced store into the mesh's [`JobBoard`] — the same board on
    /// every converged peer.
    pub async fn board(&self) -> Result<JobBoard, MeshStoreError> {
        self.store.board(self.mesh_id).await
    }

    /// A snapshot of this mesh's sync activity, for a real sync indicator:
    /// whether a round is in progress, rounds finished, operations received,
    /// and when activity last happened.
    pub fn sync_status(&self) -> SyncStatus {
        self.joined.sync_status()
    }

    /// Run a manual "sync now" checkpoint and report what arrived. Delegates to
    /// the shared drain's settle-based checkpoint: not a fake spinner and not a
    /// forced re-fetch (p2panda 0.6.1 exposes no "re-initiate" hook), it watches
    /// the live session until it goes quiet and returns the real count of
    /// operations that landed during the window. A quiet mesh reports `0` fast.
    pub async fn resync(&self) -> Result<SyncRound, MeshSyncError> {
        Ok(self.joined.resync().await)
    }

    /// Leave the sync lane and wait until its durable store handles are free.
    pub async fn leave(self) -> Result<(), MeshSyncError> {
        drop(self.watch);
        // A watcher holds the space only for a moment while it judges.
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

/// The store's watcher for one mesh: feed a gated mesh's gate and judge
/// again on a newer document, then fold the board again when the operation
/// can change who writes.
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
            // A fold that cannot read the store leaves the directory as it
            // was; the next one catches up.
            let _ = writers.refold(&store, mesh_id).await;
        });
        Some(refold)
    })
}

#[cfg(test)]
mod tests;

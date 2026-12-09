// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Who hears what a mesh store accepts (persona document D70).
//!
//! Every write into a [`MeshStore`] goes through `accept_outcome`, whatever
//! path brought it: sync, authoring, record ingress, a drop import. After
//! it inserts an operation, each watcher of that operation's mesh is called
//! with it, outside any lock the store holds. A watcher may hand back work
//! to finish before the accept returns. Every clone of a store shares its
//! watchers.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};

use p2panda_core::Operation;

use crate::store::MeshStore;
use crate::wire::MeshExt;

/// Work a watcher hands back, finished before the accept returns.
pub type Heard = Pin<Box<dyn Future<Output = ()> + Send>>;

/// A watcher: told of each operation the store inserts on its mesh.
pub type Watcher<B> =
    Arc<dyn Fn(&MeshStore<B>, &Operation<MeshExt>) -> Option<Heard> + Send + Sync>;

struct Table<B> {
    next: u64,
    by_mesh: HashMap<[u8; 32], Vec<(u64, Watcher<B>)>>,
}

/// A store's watchers, keyed by mesh id and shared by its clones.
pub struct Watchers<B> {
    table: Arc<Mutex<Table<B>>>,
}

impl<B> Clone for Watchers<B> {
    fn clone(&self) -> Self {
        Self {
            table: self.table.clone(),
        }
    }
}

impl<B> Default for Watchers<B> {
    fn default() -> Self {
        Self {
            table: Arc::new(Mutex::new(Table {
                next: 0,
                by_mesh: HashMap::new(),
            })),
        }
    }
}

/// A registered watcher. Dropping it stops the watching.
pub struct Watch {
    forget: Option<Box<dyn FnOnce() + Send + Sync>>,
}

impl Drop for Watch {
    fn drop(&mut self) {
        if let Some(forget) = self.forget.take() {
            forget();
        }
    }
}

impl<B: 'static> Watchers<B> {
    /// Call `watcher` with each operation the store inserts on `mesh_id`,
    /// until the returned [`Watch`] is dropped.
    pub fn watch(&self, mesh_id: [u8; 32], watcher: Watcher<B>) -> Watch {
        let id = {
            let mut table = self.table.lock().unwrap_or_else(PoisonError::into_inner);
            let id = table.next;
            table.next += 1;
            table
                .by_mesh
                .entry(mesh_id)
                .or_default()
                .push((id, watcher));
            id
        };
        let table = Arc::downgrade(&self.table);
        Watch {
            forget: Some(Box::new(move || {
                let Some(table) = table.upgrade() else {
                    return;
                };
                let mut table = table.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(list) = table.by_mesh.get_mut(&mesh_id) {
                    list.retain(|(held, _)| *held != id);
                    if list.is_empty() {
                        table.by_mesh.remove(&mesh_id);
                    }
                }
            })),
        }
    }
}

impl<B> Watchers<B> {
    /// Tell each watcher of `mesh_id` of `op`, and finish what they hand
    /// back. The table's lock is released before any watcher runs.
    pub(crate) async fn tell(
        &self,
        store: &MeshStore<B>,
        mesh_id: [u8; 32],
        op: &Operation<MeshExt>,
    ) {
        let watchers: Vec<Watcher<B>> = {
            let table = self.table.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(list) = table.by_mesh.get(&mesh_id) else {
                return;
            };
            list.iter().map(|(_, watcher)| watcher.clone()).collect()
        };
        for watcher in watchers {
            if let Some(heard) = watcher(store, op) {
                heard.await;
            }
        }
    }
}

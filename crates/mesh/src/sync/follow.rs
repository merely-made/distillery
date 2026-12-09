// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Who else judges its sessions again when the mesh does (persona document
//! D67, D70): a lane joined behind the mesh's own gate, such as the run
//! journal's.

use std::sync::{Arc, Mutex, PoisonError};

type Follower = Box<dyn Fn() -> bool + Send + Sync>;

/// The mesh's followers. Each is kept while it answers `true`.
#[derive(Clone, Default)]
pub(crate) struct Followers(Arc<Mutex<Vec<Follower>>>);

impl Followers {
    pub(crate) fn add(&self, follower: impl Fn() -> bool + Send + Sync + 'static) {
        self.list().push(Box::new(follower));
    }

    /// Tell each follower; drop those that answer `false`.
    pub(crate) fn tell(&self) {
        self.list().retain(|follower| follower());
    }

    fn list(&self) -> std::sync::MutexGuard<'_, Vec<Follower>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

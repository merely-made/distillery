// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The journal's lane follows the mesh's judging (persona document D67,
//! D70), and fetches again what an unlisted writer had refused when the
//! directory changes (D68).

use super::*;

impl<B: Backend + Clone + Send + Sync + 'static> PersonaRunJournal<B> {
    /// Judge the lane's live sessions again, closing each whose peer the
    /// gate no longer admits (D67).
    pub fn rejudge(&self) {
        if let Some(joined) = self.joined.lock().unwrap().as_ref() {
            joined.rejudge();
        }
    }

    /// A follower for `SyncedMesh::follow`: judges this journal's sessions
    /// whenever the mesh judges its own, while the journal lives.
    pub fn follower(self: &Arc<Self>) -> impl Fn() -> bool + Send + Sync + 'static {
        let journal = Arc::downgrade(self);
        move || {
            journal.upgrade().is_some_and(|journal| {
                journal.rejudge();
                true
            })
        }
    }
}

/// Wait for the writers' directory to change; never, without one.
pub(super) async fn directory_changed(changes: &mut Option<tokio::sync::watch::Receiver<u64>>) {
    if let Some(receiver) = changes
        && receiver.changed().await.is_ok()
    {
        return;
    }
    std::future::pending().await
}

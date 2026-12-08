// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What a maintenance pass reports after its checkpoint: this device
//! presenting changed documents, and what the mesh's door did since the
//! last pass, so an operator sees refusals and closed sessions.

use mesh::SyncStatus;
use muniment::Backend;

use super::{ResidentAuthority, ResidentReceipt};

/// The door counts the last maintenance pass saw.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DoorSeen {
    refused_at_door: u64,
    closed_by_rejudge: u64,
}

impl DoorSeen {
    /// A receipt if either count rose since the last call.
    pub(super) fn risen(&mut self, status: &SyncStatus) -> Option<ResidentReceipt> {
        let refused = status.refused_at_door.saturating_sub(self.refused_at_door);
        let closed = status
            .closed_by_rejudge
            .saturating_sub(self.closed_by_rejudge);
        self.refused_at_door = status.refused_at_door;
        self.closed_by_rejudge = status.closed_by_rejudge;
        (refused > 0 || closed > 0).then_some(ResidentReceipt::DoorActivity {
            refused_at_door: refused,
            closed_by_rejudge: closed,
        })
    }
}

impl<B: Backend + Clone + Send + Sync + 'static> ResidentAuthority<B> {
    /// The receipts after a maintenance checkpoint: presenting, then the door.
    pub(super) async fn after_maintenance(&mut self) -> Vec<ResidentReceipt> {
        let mut receipts = Vec::new();
        match self.present_if_changed().await {
            Ok(true) => receipts.push(ResidentReceipt::DevicePresented),
            Ok(false) => {},
            Err(error) => receipts.push(ResidentReceipt::PresentFailed { error }),
        }
        let status = self.authority.host().synced().sync_status();
        receipts.extend(self.door.risen(&status));
        receipts
    }
}

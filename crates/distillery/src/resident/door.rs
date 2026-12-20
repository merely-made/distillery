use mesh::SyncStatus;
use muniment::Backend;

use super::{ResidentAuthority, ResidentReceipt};

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DoorSeen {
    refused_at_door: u64,
    closed_by_rejudge: u64,
}

impl DoorSeen {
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

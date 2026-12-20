use std::net::SocketAddr;

use murm_sync::IrohOverlay;
use transport::{PeerAddr, PeerID, TransportError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListedPeerAddr {
    pub key: [u8; 32],
    pub addr: SocketAddr,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveryPlan {
    pub mdns: bool,
    pub peers: Vec<ListedPeerAddr>,
}

impl DiscoveryPlan {
    pub fn off() -> Self {
        Self {
            mdns: false,
            peers: Vec::new(),
        }
    }

    pub async fn introduce(
        &self,
        transport: &IrohOverlay,
        mesh_id: [u8; 32],
    ) -> Result<(), TransportError> {
        let overlay = murm_sync::sync_overlay_topic(mesh_id);
        for listed in &self.peers {
            let peer = PeerID::from_bytes(&listed.key)
                .map_err(|e| TransportError::Backend(format!("listed peer key: {e}")))?;
            let ticket = transport::encode_peer_ticket(peer, &[PeerAddr::Direct(listed.addr)])?;
            transport.add_peer_ticket(&ticket).await?;
            transport.set_topics(peer, &[overlay]).await?;
        }
        Ok(())
    }
}

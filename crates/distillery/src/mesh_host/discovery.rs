// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! How a host finds its peers (P6, D62): mDNS on or off, plus listed peers.

use std::net::SocketAddr;

use murm_sync::IrohOverlay;
use transport::{PeerAddr, PeerID, TransportError};

/// A peer a person listed: its carrier key, the key its transport binds,
/// and where to reach it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListedPeerAddr {
    pub key: [u8; 32],
    pub addr: SocketAddr,
}

/// The discovery setting, as the bind consumes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveryPlan {
    /// Look for peers on the local network.
    pub mdns: bool,
    pub peers: Vec<ListedPeerAddr>,
}

impl DiscoveryPlan {
    /// No discovery of either kind: what `bind_resident` has always done.
    pub fn off() -> Self {
        Self {
            mdns: false,
            peers: Vec::new(),
        }
    }

    /// Hand each listed peer to the overlay's address book and tag it for the
    /// mesh's gossip overlay, so gossip dials it without waiting on discovery.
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

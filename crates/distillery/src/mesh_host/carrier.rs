// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The transport key a mesh author is reached at, read from the board.
//!
//! An attested device's transport key is its author key (vault lock plan,
//! ruling 92; kept until P5 by persona document D58). A listed device's is
//! the carrier key its device document gives under the author's label,
//! looked up through Murm's `transport::directory` within the persona the
//! author's operations name (D45, D46, D53). Every site that dials or admits
//! a device by its author goes through here.

use mesh::DeviceDirectory;
use transport::PeerID;
use transport::directory::route_of;

/// The carrier key `author` is dialled and admitted at, or `None` when the
/// board knows no carrier for it.
pub fn carrier_of(devices: &DeviceDirectory, author: &[u8; 32]) -> Option<PeerID> {
    if devices.is_attested(author) {
        return PeerID::from_bytes(author).ok();
    }
    if !devices.is_listed(author) {
        return None;
    }
    let persona = insigne::persona_uuid(&devices.master_of(author)?);
    route_of(devices.documents(), &persona, author)
        .ok()
        .map(|device| device.carrier)
}

/// The author whose carrier is `carrier`, or `None` when no known device
/// answers at that key. A key two personas list answers nobody (D46).
pub fn author_at(devices: &DeviceDirectory, carrier: &PeerID) -> Option<[u8; 32]> {
    let key = carrier.to_bytes();
    let author = devices.author_of_carrier(&key)?;
    (carrier_of(devices, &author) == Some(*carrier)).then_some(author)
}

/// Whether the board gives `author` the carrier `carrier`.
pub fn is_carrier(devices: &DeviceDirectory, author: &[u8; 32], carrier: &PeerID) -> bool {
    carrier_of(devices, author) == Some(*carrier)
}

#[cfg(test)]
mod tests;

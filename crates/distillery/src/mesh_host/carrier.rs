use mesh::DeviceDirectory;
use transport::PeerID;
use transport::directory::route_of;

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

pub fn author_at(devices: &DeviceDirectory, carrier: &PeerID) -> Option<[u8; 32]> {
    let key = carrier.to_bytes();
    let author = devices.author_of_carrier(&key)?;
    (carrier_of(devices, &author) == Some(*carrier)).then_some(author)
}

pub fn is_carrier(devices: &DeviceDirectory, author: &[u8; 32], carrier: &PeerID) -> bool {
    carrier_of(devices, author) == Some(*carrier)
}

#[cfg(test)]
mod tests;

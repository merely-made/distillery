// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

use super::*;
use crate::persona_fixtures::{CREATED, ListedDevice, Seeds, persona};
use crate::{DeterminismClass, LeaseTerms, MESH_AUTHOR_SALT, MeshEvent, ResourceId, to_operation};
use identity::{IdentityProvider, InMemoryProvider};
use proofs::BlobRef;

const MESH: [u8; 32] = [0x6d; 32];
const NOW: u64 = 5_000;
const EXACT: LeasePolicy = LeasePolicy { max_skew_ms: 0 };

/// A device on the mesh: attested (its carrier is its author key) or listed
/// in its persona's documents (its carrier is its own key).
struct Device {
    author: MeshAuthor,
    carrier: [u8; 32],
    master: [u8; 32],
    introduction: MeshEvent,
    seq: u32,
    backlink: Option<[u8; 32]>,
}

impl Device {
    fn new(seed: u8) -> Self {
        let provider = InMemoryProvider::from_seed([seed; 32]);
        let author = MeshAuthor::in_process(&provider.derive_keypair(MESH_AUTHOR_SALT).unwrap());
        let attestation = provider.attest_derived_key(MESH_AUTHOR_SALT).unwrap();
        Self {
            carrier: author.public_key(),
            author,
            master: provider.master_public_key().to_bytes(),
            introduction: MeshEvent::DeviceAttested {
                attestation: Box::new(attestation),
            },
            seq: 0,
            backlink: None,
        }
    }

    fn listed(device: ListedDevice) -> Self {
        Self {
            carrier: device.carrier,
            master: device.author.persona().unwrap(),
            introduction: device.presented(),
            author: device.author,
            seq: 0,
            backlink: None,
        }
    }

    fn author_id(&self) -> [u8; 32] {
        self.author.public_key()
    }

    /// The transport address: the author key when attested (ruling 92),
    /// the carrier key when listed (D53).
    fn peer_id(&self) -> [u8; 32] {
        self.carrier
    }

    /// The address transports used before ruling 92.
    fn master_id(&self) -> [u8; 32] {
        self.master
    }

    fn op(&mut self, event: &MeshEvent) -> p2panda_core::Operation<crate::MeshExt> {
        let op = to_operation(&self.author, MESH, event, self.seq, self.backlink).unwrap();
        self.seq += 1;
        self.backlink = Some(*op.hash.as_bytes());
        op
    }

    fn introduce(&mut self) -> p2panda_core::Operation<crate::MeshExt> {
        let introduction = self.introduction.clone();
        self.op(&introduction)
    }
}

struct Fixture {
    poster: Device,
    server: Device,
    stranger: Device,
    board: JobBoard,
    job: JobId,
    lease: LeaseId,
    resource: ResourceId,
    offered: BTreeSet<u32>,
}

impl Fixture {
    fn new() -> Self {
        Self::with(Device::new(1), Device::new(2), Device::new(3))
    }

    /// Poster and server are two devices of one persona, the stranger a
    /// device of another; each listed with its own author and carrier key.
    fn listed() -> Self {
        let seeds = |tag, base| Seeds {
            tag,
            document: base,
            author: base + 1,
            carrier: base + 2,
        };
        let mut ring = persona(
            40,
            CREATED,
            &[seeds("aaaaaaaaaaaaaaaa", 41), seeds("bbbbbbbbbbbbbbbb", 44)],
        )
        .into_iter();
        let mut other = persona(50, CREATED, &[seeds("cccccccccccccccc", 51)]).into_iter();
        Self::with(
            Device::listed(ring.next().unwrap()),
            Device::listed(ring.next().unwrap()),
            Device::listed(other.next().unwrap()),
        )
    }

    fn with(mut poster: Device, mut server: Device, mut stranger: Device) -> Self {
        let resource = ResourceId::parse("esp.remote.burn/v1").unwrap();
        let spec = crate::JobSpec::simple(
            resource.clone(),
            "request",
            BlobRef::blake3(b"remote session request"),
            "receipt",
            1_024,
            DeterminismClass::Observed,
        )
        .leased(LeaseTerms::new(60_000, 10_000));
        let post = poster.op(&MeshEvent::JobPostedV2 {
            spec: Box::new(spec),
            nonce: 0,
            at_ms: 1_000,
        });
        let job = JobId(*post.hash.as_bytes());
        let claim = server.op(&MeshEvent::JobClaimed {
            job: job.0,
            at_ms: 2_000,
        });
        let grant = server.op(&MeshEvent::LeaseGranted {
            job: job.0,
            epoch: 0,
            granted_at_ms: 3_000,
            expires_at_ms: 63_000,
        });
        let lease = LeaseId(*grant.hash.as_bytes());
        let poster_attestation = poster.introduce();
        let server_attestation = server.introduce();
        let stranger_attestation = stranger.introduce();
        let board = JobBoard::fold(
            MESH,
            [
                &post,
                &claim,
                &grant,
                &poster_attestation,
                &server_attestation,
                &stranger_attestation,
            ],
        );
        Self {
            poster,
            server,
            stranger,
            board,
            job,
            lease,
            resource,
            offered: BTreeSet::from([0, 2]),
        }
    }

    fn signed_by(
        &self,
        signer: &MeshAuthor,
        mesh: [u8; 32],
        lease: LeaseId,
        epoch: u32,
        server_peer: [u8; 32],
        device_index: u32,
    ) -> RemoteSessionClaim {
        RemoteSessionClaim::signed(
            signer,
            mesh,
            self.job,
            lease,
            epoch,
            server_peer,
            device_index,
        )
        .unwrap()
    }

    fn claim(&self) -> RemoteSessionClaim {
        self.signed_by(
            &self.poster.author,
            MESH,
            self.lease,
            0,
            self.server.peer_id(),
            2,
        )
    }

    fn admission<'a>(&'a self, connected_peer: [u8; 32]) -> RemoteAdmission<'a> {
        RemoteAdmission {
            mesh_id: MESH,
            board: &self.board,
            server_author: self.server.author_id(),
            server_peer: self.server.peer_id(),
            connected_peer,
            requested_device: 2,
            offered_devices: &self.offered,
            expected_resource: &self.resource,
            now_ms: NOW,
            lease_policy: &EXACT,
        }
    }
}

#[test]
fn a_poster_opens_the_exact_device_under_the_servers_live_lease() {
    let fixture = Fixture::new();
    let claim = fixture.claim();
    assert_eq!(claim.job(), fixture.job);
    assert_eq!(claim.lease(), fixture.lease);
    assert_eq!(claim.epoch(), 0);
    assert_eq!(claim.device_index(), 2);
    assert_eq!(claim.client(), fixture.poster.author_id());
    assert_eq!(claim.server_peer(), fixture.server.peer_id());
    assert_eq!(
        claim.authorize(&fixture.admission(fixture.poster.peer_id())),
        Ok(())
    );

    let encoded = claim.encode().unwrap();
    assert!(encoded.len() < MAX_REMOTE_SESSION_CREDENTIAL_BYTES);
    let decoded = RemoteSessionClaim::decode(&encoded).unwrap();
    assert_eq!(decoded, claim);
    assert_eq!(
        decoded.authorize(&fixture.admission(fixture.poster.peer_id())),
        Ok(())
    );
}

#[test]
fn another_ring_member_cannot_hijack_the_posters_lease() {
    let fixture = Fixture::new();
    let claim = fixture.signed_by(
        &fixture.stranger.author,
        MESH,
        fixture.lease,
        0,
        fixture.server.peer_id(),
        2,
    );
    assert_eq!(
        claim.authorize(&fixture.admission(fixture.stranger.peer_id())),
        Err(RemoteClaimError::NotJobPoster)
    );
}

#[test]
fn authenticated_client_and_server_transport_identities_are_bound() {
    let fixture = Fixture::new();
    assert_eq!(
        fixture
            .claim()
            .authorize(&fixture.admission(fixture.stranger.peer_id())),
        Err(RemoteClaimError::WrongClientPeer)
    );

    let elsewhere = fixture.signed_by(
        &fixture.poster.author,
        MESH,
        fixture.lease,
        0,
        fixture.stranger.peer_id(),
        2,
    );
    assert_eq!(
        elsewhere.authorize(&fixture.admission(fixture.poster.peer_id())),
        Err(RemoteClaimError::WrongServer)
    );

    let mut wrong_server = fixture.admission(fixture.poster.peer_id());
    wrong_server.server_author = fixture.stranger.author_id();
    assert_eq!(
        fixture.claim().authorize(&wrong_server),
        Err(RemoteClaimError::UnattestedServer)
    );
}

/// Ruling 92's control: a device is addressed by its author key, so one
/// answering as its master, the address transports used before, is
/// refused on either side.
#[test]
fn a_device_answering_as_its_master_is_refused() {
    let fixture = Fixture::new();
    assert_eq!(
        fixture
            .claim()
            .authorize(&fixture.admission(fixture.poster.master_id())),
        Err(RemoteClaimError::WrongClientPeer)
    );

    let at_master = fixture.signed_by(
        &fixture.poster.author,
        MESH,
        fixture.lease,
        0,
        fixture.server.master_id(),
        2,
    );
    let mut admission = fixture.admission(fixture.poster.peer_id());
    admission.server_peer = fixture.server.master_id();
    assert_eq!(
        at_master.authorize(&admission),
        Err(RemoteClaimError::UnattestedServer)
    );
}

#[test]
fn mesh_lease_epoch_resource_and_device_are_all_exact() {
    let fixture = Fixture::new();
    let cases = [
        (
            fixture.signed_by(
                &fixture.poster.author,
                [9; 32],
                fixture.lease,
                0,
                fixture.server.peer_id(),
                2,
            ),
            RemoteClaimError::WrongMesh,
        ),
        (
            fixture.signed_by(
                &fixture.poster.author,
                MESH,
                LeaseId([7; 32]),
                0,
                fixture.server.peer_id(),
                2,
            ),
            RemoteClaimError::LeaseNotHeld,
        ),
        (
            fixture.signed_by(
                &fixture.poster.author,
                MESH,
                fixture.lease,
                1,
                fixture.server.peer_id(),
                2,
            ),
            RemoteClaimError::LeaseNotHeld,
        ),
        (
            fixture.signed_by(
                &fixture.poster.author,
                MESH,
                fixture.lease,
                0,
                fixture.server.peer_id(),
                1,
            ),
            RemoteClaimError::WrongDevice,
        ),
    ];
    for (claim, expected) in cases {
        assert_eq!(
            claim.authorize(&fixture.admission(fixture.poster.peer_id())),
            Err(expected)
        );
    }

    let mut unoffered = fixture.admission(fixture.poster.peer_id());
    unoffered.requested_device = 1;
    let claim = fixture.signed_by(
        &fixture.poster.author,
        MESH,
        fixture.lease,
        0,
        fixture.server.peer_id(),
        1,
    );
    assert_eq!(
        claim.authorize(&unoffered),
        Err(RemoteClaimError::DeviceNotOffered)
    );

    let other_resource = ResourceId::parse("esp.remote.other/v1").unwrap();
    let mut wrong_resource = fixture.admission(fixture.poster.peer_id());
    wrong_resource.expected_resource = &other_resource;
    assert_eq!(
        fixture.claim().authorize(&wrong_resource),
        Err(RemoteClaimError::WrongResource)
    );

    let mut expired = fixture.admission(fixture.poster.peer_id());
    expired.now_ms = 63_000;
    assert_eq!(
        fixture.claim().authorize(&expired),
        Err(RemoteClaimError::LeaseNotHeld)
    );
}

#[test]
fn tampering_and_unbounded_credentials_are_refused() {
    let fixture = Fixture::new();
    let mut claim = fixture.claim();
    claim.device_index = 0;
    assert_eq!(
        claim.authorize(&fixture.admission(fixture.poster.peer_id())),
        Err(RemoteClaimError::Signature)
    );
    assert_eq!(
        RemoteSessionClaim::decode(&vec![0; MAX_REMOTE_SESSION_CREDENTIAL_BYTES + 1]),
        Err(RemoteClaimError::CredentialTooLarge)
    );
}

/// The twin of the test above for a listed device: it is addressed by its
/// carrier key, so one answering as its author key is refused on either side.
#[test]
fn a_listed_device_answering_as_its_author_is_refused() {
    let fixture = Fixture::listed();
    assert_ne!(fixture.poster.peer_id(), fixture.poster.author_id());
    assert_eq!(
        fixture
            .claim()
            .authorize(&fixture.admission(fixture.poster.peer_id())),
        Ok(()),
        "on their carrier keys the listed devices are admitted"
    );
    assert_eq!(
        fixture
            .claim()
            .authorize(&fixture.admission(fixture.poster.author_id())),
        Err(RemoteClaimError::WrongClientPeer)
    );

    let at_author = fixture.signed_by(
        &fixture.poster.author,
        MESH,
        fixture.lease,
        0,
        fixture.server.author_id(),
        2,
    );
    let mut admission = fixture.admission(fixture.poster.peer_id());
    admission.server_peer = fixture.server.author_id();
    assert_eq!(
        at_author.authorize(&admission),
        Err(RemoteClaimError::UnattestedServer)
    );
}

#[test]
fn listed_devices_bind_client_and_server_carriers() {
    let fixture = Fixture::listed();
    let devices = fixture.board.devices();
    for device in [&fixture.poster, &fixture.server, &fixture.stranger] {
        assert!(devices.is_listed(&device.author_id()));
        assert!(!devices.is_attested(&device.author_id()));
        assert_eq!(
            devices.carrier_of(&device.author_id()),
            Some(device.peer_id())
        );
        assert_eq!(
            devices.author_of_carrier(&device.peer_id()),
            Some(device.author_id())
        );
        assert_eq!(
            devices.master_of(&device.author_id()),
            Some(device.master_id())
        );
    }
    assert_eq!(
        fixture
            .claim()
            .authorize(&fixture.admission(fixture.stranger.peer_id())),
        Err(RemoteClaimError::WrongClientPeer)
    );
    let hijack = fixture.signed_by(
        &fixture.stranger.author,
        MESH,
        fixture.lease,
        0,
        fixture.server.peer_id(),
        2,
    );
    assert_eq!(
        hijack.authorize(&fixture.admission(fixture.stranger.peer_id())),
        Err(RemoteClaimError::NotJobPoster)
    );
    let mut wrong_server = fixture.admission(fixture.poster.peer_id());
    wrong_server.server_author = fixture.stranger.author_id();
    assert_eq!(
        fixture.claim().authorize(&wrong_server),
        Err(RemoteClaimError::UnattestedServer)
    );
}

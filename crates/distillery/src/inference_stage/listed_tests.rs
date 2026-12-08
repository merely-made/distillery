// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Stage admission for devices listed in their persona's documents, whose
//! author key and carrier key differ (persona document D45, D53).

use mesh::persona_fixtures::{CREATED, ListedDevice, Seeds, key, persona};
use mesh::spec::DeterminismClass;
use mesh::{BlobRef, JobSpec, LeaseTerms, MeshAuthor, MeshEvent, to_operation};

use super::*;
use crate::mesh_host::ManualClock;

pub(crate) const MESH: [u8; 32] = [0x73; 32];
pub(crate) const EXACT: LeasePolicy = LeasePolicy { max_skew_ms: 0 };
/// Seed of a key no document lists.
pub(crate) const STRANGER: u8 = 99;

struct Log<'a> {
    author: &'a MeshAuthor,
    seq: u32,
    backlink: Option<[u8; 32]>,
}

impl Log<'_> {
    fn op(&mut self, event: &MeshEvent) -> p2panda_core::Operation<mesh::MeshExt> {
        let op = to_operation(self.author, MESH, event, self.seq, self.backlink).unwrap();
        self.seq += 1;
        self.backlink = Some(*op.hash.as_bytes());
        op
    }
}

/// Two listed devices of one persona: the client posted a stage job for the
/// server, and the server holds its lease at epoch 0.
pub(crate) struct Ring {
    pub(crate) client: ListedDevice,
    pub(crate) server: ListedDevice,
    pub(crate) server_carrier_seed: u8,
    pub(crate) board: JobBoard,
    pub(crate) job: JobId,
    pub(crate) lease: LeaseId,
}

impl Ring {
    pub(crate) fn new() -> Self {
        let seeds = |tag, base| Seeds {
            tag,
            document: base,
            author: base + 1,
            carrier: base + 2,
        };
        let mut devices = persona(
            80,
            CREATED,
            &[seeds("aaaaaaaaaaaaaaaa", 81), seeds("bbbbbbbbbbbbbbbb", 84)],
        )
        .into_iter();
        let client = devices.next().unwrap();
        let server = devices.next().unwrap();
        let mut poster = Log {
            author: &client.author,
            seq: 0,
            backlink: None,
        };
        let mut holder = Log {
            author: &server.author,
            seq: 0,
            backlink: None,
        };
        let spec = JobSpec::simple(
            stage_resource(server.author_key()),
            "stage",
            BlobRef::blake3(b"stage input"),
            "receipt",
            256,
            DeterminismClass::Observed,
        )
        .leased(LeaseTerms::new(60_000, 10_000));
        let post = poster.op(&MeshEvent::JobPostedV2 {
            spec: Box::new(spec),
            nonce: 0,
            at_ms: 1_000,
        });
        let job = JobId(*post.hash.as_bytes());
        let claim = holder.op(&MeshEvent::JobClaimed {
            job: job.0,
            at_ms: 2_000,
        });
        let grant = holder.op(&MeshEvent::LeaseGranted {
            job: job.0,
            epoch: 0,
            granted_at_ms: 3_000,
            expires_at_ms: 63_000,
        });
        let lease = LeaseId(*grant.hash.as_bytes());
        let client_presents = poster.op(&client.presented());
        let server_presents = holder.op(&server.presented());
        let board = JobBoard::fold(
            MESH,
            [&post, &claim, &grant, &client_presents, &server_presents],
        );
        Self {
            client,
            server,
            server_carrier_seed: 86,
            board,
            job,
            lease,
        }
    }

    /// The client's claim on the server's lease, naming `server_peer`.
    pub(crate) fn claim(&self, server_peer: [u8; 32]) -> RemoteSessionClaim {
        RemoteSessionClaim::signed(
            &self.client.author,
            MESH,
            self.job,
            self.lease,
            0,
            server_peer,
            0,
        )
        .unwrap()
    }

    /// A stage service for the server's author whose transport binds the
    /// key made from `seed`.
    async fn mount(&self, seed: u8) -> (Arc<StageService>, Arc<IrohTransport>) {
        let network = Arc::new(IrohTransport::builder(&key(seed)).bind().await.unwrap());
        let service = StageService::mount(
            network.clone(),
            MESH,
            self.server.author_key(),
            Arc::new(ManualClock::at(5_000)),
            EXACT,
            StageSettings {
                max_hidden_bytes: 1024,
                call_timeout: Duration::from_secs(1),
                poll_every: Duration::from_millis(5),
                requires: mesh::ResourceRequirements::cpu(),
            },
            Arc::new(|_, _| Err("not used".into())),
            Arc::new(|_| true),
        )
        .await
        .unwrap();
        service.refresh(self.board.clone());
        (service, network)
    }
}

fn authorize(service: &StageService, claim: &RemoteSessionClaim, peer: [u8; 32]) -> Result<(), String> {
    let state = service.state.read().unwrap();
    service.authorize_claim(claim, peer, &state)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_listed_clients_claim_is_admitted_on_its_carrier_and_refused_on_its_author() {
    let ring = Ring::new();
    assert_ne!(ring.client.author_key(), ring.client.carrier);
    let (service, network) = ring.mount(ring.server_carrier_seed).await;
    assert_eq!(service.server_peer(), ring.server.carrier);
    assert_eq!(service.author(), ring.server.author_key());
    let claim = ring.claim(ring.server.carrier);

    // Positive control: the client's carrier opens the session.
    assert_eq!(authorize(&service, &claim, ring.client.carrier), Ok(()));
    assert_eq!(
        service.discovery_permitted(ring.client.carrier),
        Ok(ring.client.author_key())
    );

    // Its author key is no address.
    assert!(authorize(&service, &claim, ring.client.author_key()).is_err());
    assert!(service.discovery_permitted(ring.client.author_key()).is_err());
    // Nor is the server's: a claim must name the server's carrier.
    let at_author = ring.claim(ring.server.author_key());
    assert!(authorize(&service, &at_author, ring.client.carrier).is_err());

    service.shutdown().await.unwrap();
    network.close().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_service_whose_transport_is_not_its_authors_carrier_admits_nothing() {
    let ring = Ring::new();
    let job = ring.board.job(ring.job).unwrap();

    // Positive control: on its listed carrier the server takes the job and
    // admits the claim.
    let (listed, listed_network) = ring.mount(ring.server_carrier_seed).await;
    assert!(listed.resource().available_for(job));
    assert_eq!(
        authorize(&listed, &ring.claim(listed.server_peer()), ring.client.carrier),
        Ok(())
    );

    // On a key its documents do not list, the same author mounts but takes
    // nothing, admits nothing, and says why.
    let (unlisted, unlisted_network) = ring.mount(STRANGER).await;
    assert_eq!(unlisted.author(), ring.server.author_key());
    assert_ne!(unlisted.server_peer(), ring.server.carrier);
    assert!(!unlisted.resource().available_for(job));
    let refused = authorize(
        &unlisted,
        &ring.claim(unlisted.server_peer()),
        ring.client.carrier,
    )
    .unwrap_err();
    assert!(refused.contains("carrier"), "{refused}");
    let refused = unlisted
        .discovery_permitted(ring.client.carrier)
        .unwrap_err();
    assert!(refused.contains("carrier"), "{refused}");

    for (service, network) in [(listed, listed_network), (unlisted, unlisted_network)] {
        service.shutdown().await.unwrap();
        network.close().await.unwrap();
    }
}

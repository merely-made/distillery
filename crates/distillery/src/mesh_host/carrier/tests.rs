// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

use mesh::persona_fixtures::{CREATED, Seeds, persona};
use mesh::{JobBoard, MESH_AUTHOR_SALT, MeshAuthor, MeshEvent, to_operation};
use personae::{IdentityProvider, InMemoryProvider};

use super::*;

const MESH: [u8; 32] = [0x6e; 32];

fn seeds(tag: &'static str, base: u8) -> Seeds {
    Seeds {
        tag,
        document: base,
        author: base + 1,
        carrier: base + 2,
    }
}

fn introduce(author: &MeshAuthor, event: MeshEvent) -> p2panda_core::Operation<mesh::MeshExt> {
    to_operation(author, MESH, &event, 0, None).unwrap()
}

#[test]
fn an_attested_author_is_its_own_carrier_and_a_listed_one_is_not() {
    let provider = InMemoryProvider::from_seed([7; 32]);
    let attested = MeshAuthor::in_process(&provider.derive_keypair(MESH_AUTHOR_SALT).unwrap());
    let attestation = provider.attest_derived_key(MESH_AUTHOR_SALT).unwrap();
    let listed = persona(60, CREATED, &[seeds("aaaaaaaaaaaaaaaa", 61)])
        .pop()
        .unwrap();
    let board = JobBoard::fold(
        MESH,
        [
            &introduce(
                &attested,
                MeshEvent::DeviceAttested {
                    attestation: Box::new(attestation),
                },
            ),
            &introduce(&listed.author, listed.presented()),
        ],
    );
    let devices = board.devices();

    // Positive control: the attested device answers at its author key.
    let attested_key = attested.public_key();
    let at = PeerID::from_bytes(&attested_key).unwrap();
    assert_eq!(carrier_of(devices, &attested_key), Some(at));
    assert_eq!(author_at(devices, &at), Some(attested_key));

    // The listed device answers at its carrier key, never its author key.
    let author = listed.author_key();
    let carrier = PeerID::from_bytes(&listed.carrier).unwrap();
    assert_ne!(author, listed.carrier);
    assert_eq!(carrier_of(devices, &author), Some(carrier));
    assert_eq!(author_at(devices, &carrier), Some(author));
    assert_eq!(author_at(devices, &PeerID::from_bytes(&author).unwrap()), None);
    assert!(is_carrier(devices, &author, &carrier));
    assert!(!is_carrier(devices, &author, &PeerID::from_bytes(&author).unwrap()));

    // The board's own answer agrees, so admission in `mesh` and routing
    // here read one rule.
    for key in [attested_key, author] {
        assert_eq!(
            carrier_of(devices, &key).map(|peer| peer.to_bytes()),
            devices.carrier_of(&key)
        );
    }
}

#[test]
fn an_author_no_document_lists_has_no_carrier() {
    let listed = persona(70, CREATED, &[seeds("bbbbbbbbbbbbbbbb", 71)])
        .pop()
        .unwrap();
    // Positive control: presented, the device has a carrier.
    let presented = JobBoard::fold(MESH, [&introduce(&listed.author, listed.presented())]);
    assert!(carrier_of(presented.devices(), &listed.author_key()).is_some());

    // Its operations alone, without the documents, give it none.
    let unpresented = JobBoard::fold(
        MESH,
        [&introduce(
            &listed.author,
            MeshEvent::JobClaimed {
                job: [1; 32],
                at_ms: 0,
            },
        )],
    );
    let devices = unpresented.devices();
    assert_eq!(carrier_of(devices, &listed.author_key()), None);
    let carrier = PeerID::from_bytes(&listed.carrier).unwrap();
    assert_eq!(author_at(devices, &carrier), None);
}

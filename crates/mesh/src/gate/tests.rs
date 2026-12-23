use std::sync::Arc;
use std::time::Duration;

use identity::{Ed25519Keypair, IdentityProvider, InMemoryProvider};
use murm_sync::{IrohOverlay, SpaceGate};
use transport::{IrohTransport, PeerID};

use super::*;
use crate::directory::MESH_AUTHOR_SALT;
use crate::store::MeshStore;
use crate::sync::SyncedMesh;
use crate::wire::JobKind;
use crate::{JobId, MeshAuthor};

const MESH: [u8; 32] = [0x6a; 32];

struct Attested {
    master: [u8; 32],
    key: Ed25519Keypair,
    attestation: DerivedKeyAttestation,
}

fn attested(seed: u8) -> Attested {
    let provider = InMemoryProvider::from_seed([seed; 32]);
    Attested {
        master: provider.master_public_key().to_bytes(),
        key: provider.derive_keypair(MESH_AUTHOR_SALT).unwrap(),
        attestation: provider.attest_derived_key(MESH_AUTHOR_SALT).unwrap(),
    }
}

impl Attested {
    fn author(&self) -> [u8; 32] {
        self.key.public_key().to_bytes()
    }

    fn proof(&self) -> Vec<u8> {
        match attestation_proof(&self.attestation) {
            Offered::Proof(bytes) => bytes,
            Offered::Documents(_) => unreachable!(),
        }
    }
}

#[test]
fn a_proof_admits_only_the_key_it_attests_under_an_accepted_master() {
    let (a, b) = (attested(40), attested(41));
    let accepted = Accepted::new([a.master]);
    assert!(
        proof_admits(&accepted, a.author(), &a.proof()),
        "the right key"
    );

    assert!(!proof_admits(&accepted, b.author(), &a.proof()));
    assert!(!proof_admits(&accepted, b.author(), &b.proof()));
    assert!(!proof_admits(&accepted, a.author(), b"not an attestation"));
    assert!(!proof_admits(&accepted, a.author(), &[]));
    let mut long = a.proof();
    long.resize(MAX_PROOF_BYTES + 1, 0);
    assert!(!proof_admits(&accepted, a.author(), &long));
    let mut cut = a.proof();
    cut.pop();
    assert!(!proof_admits(&accepted, a.author(), &cut));
}

#[test]
fn the_gate_judges_a_proof_by_the_session_peer() {
    let (a, b) = (attested(42), attested(43));
    let accepted = Accepted::new([a.master]);
    let gate = mesh_gate(&accepted, || Offered::Proof(Vec::new()));
    let peer = |device: &Attested| PeerID::from_bytes(&device.author()).unwrap();
    assert!(gate.judge(peer(&a), &Offered::Proof(a.proof())).is_ok());
    assert!(gate.stands(peer(&a)));
    assert!(gate.judge(peer(&b), &Offered::Proof(a.proof())).is_err());
    assert!(gate.judge(peer(&b), &Offered::Proof(b.proof())).is_err());

    accepted.replace([b.master]);
    assert!(gate.judge(peer(&b), &Offered::Proof(b.proof())).is_ok());
    assert!(!gate.stands(peer(&a)));
}

#[test]
fn a_kept_master_survives_a_replacement() {
    let accepted = Accepted::new([[1; 32]]);
    accepted.keep([9; 32]);
    let shared = accepted.clone();
    shared.replace([[2; 32]]);
    assert!(!accepted.accepts(&[1; 32]));
    assert!(accepted.accepts(&[2; 32]) && accepted.accepts(&[9; 32]));
    assert_eq!(accepted.masters().len(), 2);
}

#[tokio::test]
async fn a_gate_fed_the_board_refuses_a_device_the_board_knows_is_dropped() {
    use crate::persona_fixtures::{CREATED, Seeds, persona, public};
    use crate::wire::to_operation;
    use murm_sync::Presented;

    const MASTER: u8 = 50;
    let seeds = |tag, base| Seeds {
        tag,
        document: base,
        author: base + 1,
        carrier: base + 2,
    };
    let (alice, bob) = (seeds("aaaaaaaaaaaaaaaa", 51), seeds("bbbbbbbbbbbbbbbb", 54));
    let both = persona(MASTER, CREATED, &[alice, bob]);
    let alone = persona(MASTER, "2026-12-09T00:00:00Z", &[alice]);
    let bob_offers = Offered::Documents(Presented {
        persona: both[1].persona_document.clone(),
        device: both[1].device_document.clone(),
    });
    let bob_peer = PeerID::from_bytes(&both[1].carrier).unwrap();
    let gate = || {
        mesh_gate(&Accepted::new([public(MASTER)]), || {
            Offered::Proof(Vec::new())
        })
    };

    let store = MeshStore::in_memory();
    let first = to_operation(&both[0].author, MESH, &both[0].presented(), 0, None).unwrap();
    assert!(store.accept(MESH, &first).await.unwrap());
    let before = gate();
    assert!(feed_board(&before, &store.board(MESH).await.unwrap()));
    assert!(before.judge(bob_peer, &bob_offers).is_ok(), "listed");

    let back = Some(*first.hash.as_bytes());
    let second = to_operation(&alone[0].author, MESH, &alone[0].presented(), 1, back).unwrap();
    assert!(store.accept(MESH, &second).await.unwrap());
    let after = gate();
    assert!(feed_board(&after, &store.board(MESH).await.unwrap()));
    assert!(after.judge(bob_peer, &bob_offers).is_err(), "dropped");
}

async fn overlay(key: &Ed25519Keypair) -> IrohOverlay {
    let carrier = IrohTransport::builder(key).bind().await.expect("bind");
    IrohOverlay::builder()
        .gossip()
        .mount(Arc::new(carrier))
        .await
        .expect("mount")
}

async fn join(
    device: &Attested,
    accepted: &Accepted,
) -> (IrohOverlay, SyncedMesh<muniment::MemoryBackend>) {
    let overlay = overlay(&device.key).await;
    let offer = attestation_proof(&device.attestation);
    let gate = Arc::new(mesh_gate(accepted, move || offer.clone()));
    let (host, peers) = overlay.space_parts().unwrap();
    let synced = SyncedMesh::join_gated(&host, &peers, MeshStore::in_memory(), MESH, gate)
        .await
        .unwrap();
    (overlay, synced)
}

async fn introduce(from: &IrohOverlay, to: &IrohOverlay, key: [u8; 32]) {
    from.add_peer(to.endpoint_addr().await.unwrap())
        .await
        .unwrap();
    let peer = PeerID::from_bytes(&key).unwrap();
    from.set_topics(peer, &[murm_sync::sync_overlay_topic(MESH)])
        .await
        .unwrap();
}

async fn post(mesh: &SyncedMesh<muniment::MemoryBackend>, by: &Attested, nonce: u64) -> JobId {
    let event = crate::MeshEvent::JobPosted {
        kind: JobKind::Echo,
        payload: b"gated".to_vec(),
        nonce,
        at_ms: nonce,
    };
    let op = mesh
        .author(&MeshAuthor::in_process(&by.key), &event)
        .await
        .unwrap();
    JobId(*op.hash.as_bytes())
}

async fn sees(mesh: &SyncedMesh<muniment::MemoryBackend>, job: JobId, within: Duration) -> bool {
    tokio::time::timeout(within, async {
        while mesh.board().await.unwrap().job(job).is_none() {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .is_ok()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_changed_set_closes_a_session_once_judged_again() {
    let (a, b) = (attested(44), attested(45));
    let a_accepts = Accepted::new([a.master, b.master]);
    let b_accepts = Accepted::new([a.master, b.master]);
    let (a_overlay, a_mesh) = join(&a, &a_accepts).await;
    let (b_overlay, b_mesh) = join(&b, &b_accepts).await;
    introduce(&a_overlay, &b_overlay, b.author()).await;
    introduce(&b_overlay, &a_overlay, a.author()).await;

    let first = post(&a_mesh, &a, 1).await;
    assert!(
        sees(&b_mesh, first, Duration::from_secs(30)).await,
        "admitted"
    );
    assert_eq!(b_mesh.sync_status().closed_by_rejudge, 0);

    b_accepts.replace([b.master]);
    b_mesh.rejudge();
    assert_eq!(
        b_mesh.sync_status().closed_by_rejudge,
        1,
        "the session closed"
    );
    let second = post(&a_mesh, &a, 2).await;
    assert!(
        !sees(&b_mesh, second, Duration::from_secs(3)).await,
        "nothing more crosses"
    );
    a_mesh.leave().await.unwrap();
    b_mesh.leave().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_presentation_the_store_takes_directly_closes_a_dropped_session() {
    use crate::persona_fixtures::{CREATED, ListedDevice, Seeds, key, persona, public};
    use crate::wire::to_operation;
    use murm_sync::Presented;

    const MASTER: u8 = 110;
    let seeds = |tag, base| Seeds {
        tag,
        document: base,
        author: base + 1,
        carrier: base + 2,
    };
    let (alice, bob) = (
        seeds("aaaaaaaaaaaaaaaa", 111),
        seeds("bbbbbbbbbbbbbbbb", 114),
    );
    let both = persona(MASTER, CREATED, &[alice, bob]);
    let alone = persona(MASTER, "2026-12-09T00:00:00Z", &[alice]);
    let accepted = Accepted::new([public(MASTER)]);
    let join_listed = |device: &ListedDevice, carrier: u8| {
        let offer = Offered::Documents(Presented {
            persona: device.persona_document.clone(),
            device: device.device_document.clone(),
        });
        let gate = Arc::new(mesh_gate(&accepted, move || offer.clone()));
        async move {
            let overlay = overlay(&key(carrier)).await;
            let (host, peers) = overlay.space_parts().unwrap();
            let synced = SyncedMesh::join_gated(&host, &peers, MeshStore::in_memory(), MESH, gate)
                .await
                .unwrap();
            (overlay, synced)
        }
    };
    let (a_overlay, a_mesh) = join_listed(&both[0], alice.carrier).await;
    let (b_overlay, b_mesh) = join_listed(&both[1], bob.carrier).await;
    introduce(&a_overlay, &b_overlay, both[1].carrier).await;
    introduce(&b_overlay, &a_overlay, both[0].carrier).await;
    let post = |nonce: u64| crate::MeshEvent::JobPosted {
        kind: JobKind::Echo,
        payload: b"direct".to_vec(),
        nonce,
        at_ms: nonce,
    };

    let carried = a_mesh.author(&both[0].author, &post(1)).await.unwrap();
    assert!(
        sees(
            &b_mesh,
            JobId(*carried.hash.as_bytes()),
            Duration::from_secs(30)
        )
        .await,
        "bob's session is live"
    );
    assert_eq!(a_mesh.sync_status().closed_by_rejudge, 0);

    let back = Some(*carried.hash.as_bytes());
    let newer = to_operation(&alone[0].author, MESH, &alone[0].presented(), 1, back).unwrap();
    assert!(
        a_mesh
            .store()
            .accept_outcome(MESH, &newer)
            .await
            .unwrap()
            .inserted()
    );
    assert!(
        a_mesh.sync_status().closed_by_rejudge >= 1,
        "bob's session closed as the store took it"
    );
    let third = a_mesh.author(&both[0].author, &post(3)).await.unwrap();
    assert!(
        !sees(
            &b_mesh,
            JobId(*third.hash.as_bytes()),
            Duration::from_secs(3)
        )
        .await,
        "nothing more reaches bob"
    );
    a_mesh.leave().await.unwrap();
    b_mesh.leave().await.unwrap();
}

#[test]
fn a_persona_under_a_root_is_accepted_by_name_until_its_root_is_replaced() {
    use crate::persona_fixtures::{CREATED, Seeds, persona_by_root, public};
    let device = |tag, base| Seeds { tag, document: base, author: base + 1, carrier: base + 2 };
    let (a, b) = (device("aaaaaaaaaaaaaaaa", 52), device("bbbbbbbbbbbbbbbb", 56));
    let stolen = persona_by_root(50, 51, CREATED, &[b]);
    let restored = persona_by_root(50, 60, "2026-12-09T00:00:00Z", &[a]);
    let gate = mesh_gate(&Accepted::new([public(50)]), || Offered::Proof(Vec::new()));
    let offered = |device: &crate::persona_fixtures::ListedDevice| {
        Offered::Documents(murm_sync::Presented {
            persona: device.persona_document.clone(),
            device: device.device_document.clone(),
        })
    };
    let peer = |device: &crate::persona_fixtures::ListedDevice| {
        PeerID::from_bytes(&device.carrier).unwrap()
    };
    gate.judge(peer(&stolen[0]), &offered(&stolen[0])).unwrap();
    assert!(gate.stands(peer(&stolen[0])));
    gate.judge(peer(&restored[0]), &offered(&restored[0])).unwrap();
    assert!(!gate.stands(peer(&stolen[0])));
    assert!(gate.judge(peer(&stolen[0]), &offered(&stolen[0])).is_err());
    let by_root = mesh_gate(&Accepted::new([public(60)]), || Offered::Proof(Vec::new()));
    assert!(by_root.judge(peer(&restored[0]), &offered(&restored[0])).is_err());
}

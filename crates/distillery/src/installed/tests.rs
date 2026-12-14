use std::time::Duration;

use mesh::{
    AvailabilityPolicy, ErasurePolicy, KeepBound, LeasePolicy, MeshRetentionPolicy,
    PolicyRevision,
};
#[path = "../../tests/support/attested.rs"]
mod attested;

use super::*;
use crate::RetentionSettings;

const MESH: [u8; 32] = [0xD1; 32];
const PROTECTION: &str = "released by the test custodian";

/// A test lane holding only the attested mesh key.
fn released(seed: u8) -> Arc<dyn IdentityProvider> {
    Arc::new(attested::Release::issue([seed; 32]).into_provider())
}

#[test]
fn the_attested_fixture_refuses_other_salts() {
    let lane = released(0x65);
    assert!(matches!(
        lane.derive_keypair(b"other"),
        Err(personae::IdentityError::Locked)
    ));
    assert!(matches!(
        lane.attest_derived_key(b"other"),
        Err(personae::IdentityError::Locked)
    ));
}

#[test]
fn settings_bind_only_an_explicit_profile_and_reject_unknown_policy() {
    let directory = tempfile::tempdir().unwrap();
    let settings =
        InstalledAuthority::configure(directory.path(), ProfileId("research".into())).unwrap();

    assert_eq!(settings.profile, "research");
    assert_eq!(
        distillery_settings_path(directory.path()),
        directory.path().join("distillery/settings.json")
    );
    assert_eq!(
        InstalledSettings::load(directory.path()).unwrap(),
        Some(settings)
    );
    InstalledAuthority::configure(directory.path(), ProfileId("work".into())).unwrap();
    assert_eq!(
        InstalledSettings::load(directory.path()).unwrap(),
        Some(InstalledSettings::new(ProfileId("work".into())).unwrap()),
        "reconfiguration replaces the prior selection on every platform"
    );

    let path = distillery_settings_path(directory.path());
    let json = fs::read_to_string(&path).unwrap();
    assert!(json.contains("\"profile\": \"work\""));
    assert!(!json.contains("research"));
    assert!(!json.contains("seed"));
    assert!(!path.with_extension("json.tmp").exists());
    assert!(!path.with_extension("json.previous").exists());
    fs::write(&path, r#"{"profile":"research","tick_every_ms":5}"#).unwrap();
    assert!(InstalledSettings::load(directory.path()).is_err());
}

#[test]
fn configured_profile_reopens_stably_and_names_private_mesh_paths() {
    let directory = tempfile::tempdir().unwrap();
    let profile = ProfileId("research".into());
    InstalledAuthority::configure(directory.path(), profile.clone()).unwrap();

    let first = InstalledAuthority::open(directory.path(), released(0x61), PROTECTION).unwrap();
    let first_author = first.mesh_author().unwrap().public_key();
    let first_transport = first.transport_identity().unwrap().public_key();
    let master = first.master_public_key();
    assert_eq!(first.profile(), profile);
    assert_eq!(first.protection(), PROTECTION);
    assert_ne!(first_author, master, "mesh author is profile-derived");
    assert_eq!(
        first_transport, first_author,
        "the mesh author is the transport identity (ruling 92)"
    );
    let paths = first.paths(MESH);
    assert_eq!(paths.mesh_store_path(), paths.root().join("mesh.redb"));
    assert_eq!(paths.blob_store_root(), paths.root().join("blobs"));
    drop(first);

    let reopened =
        InstalledAuthority::open(directory.path(), released(0x61), PROTECTION).unwrap();
    assert_eq!(
        reopened.mesh_author().unwrap().public_key(),
        first_author,
        "the persisted profile, not an environment seed, owns the mesh author"
    );
}

#[test]
fn the_personal_mesh_is_derived_stably_and_is_not_the_author_or_the_transport() {
    let directory = tempfile::tempdir().unwrap();
    let profile = ProfileId("research".into());
    InstalledAuthority::configure(directory.path(), profile).unwrap();

    let first = InstalledAuthority::open(directory.path(), released(0x62), PROTECTION).unwrap();
    let mesh_id = first.personal_mesh_id().unwrap();
    assert_ne!(
        mesh_id,
        first.mesh_author().unwrap().public_key(),
        "the name of the room must not be the name of the speaker"
    );
    assert_ne!(
        mesh_id,
        first.transport_identity().unwrap().public_key()
    );
    drop(first);

    let reopened =
        InstalledAuthority::open(directory.path(), released(0x62), PROTECTION).unwrap();
    assert_eq!(
        reopened.personal_mesh_id().unwrap(),
        mesh_id,
        "a derived mesh id must not drift across opens: nothing stores it"
    );

    // A different profile is a different personal mesh, which is what makes
    // the derivation safe to do without asking.
    let other = ProfileId("burner".into());
    InstalledAuthority::configure(directory.path(), other).unwrap();
    let burner =
        InstalledAuthority::open(directory.path(), released(0x63), PROTECTION).unwrap();
    assert_ne!(burner.personal_mesh_id().unwrap(), mesh_id);
}

#[tokio::test]
async fn binding_requires_mesh_and_device_facts_from_the_caller() {
    bind_loopback(0x64).await;
}

/// A host running its works in a `LocalSet` on a multi-thread runtime, as
/// Graphshell's resident tests do, binds an attested resident.
#[tokio::test(flavor = "multi_thread")]
async fn an_attested_resident_binds_inside_a_local_set() {
    tokio::task::LocalSet::new().run_until(bind_loopback(0x65)).await;
}

async fn bind_loopback(seed: u8) {
    let directory = tempfile::tempdir().unwrap();
    let profile = ProfileId("research".into());
    InstalledAuthority::configure(directory.path(), profile).unwrap();
    let authority =
        InstalledAuthority::open(directory.path(), released(seed), PROTECTION).unwrap();
    let author = authority.mesh_author().unwrap();
    let policy = MeshRetentionPolicy {
        revision: PolicyRevision([0x41; 32]),
        checkpoint_authority: author.public_key(),
        retired_authorities: Vec::new(),
        availability: AvailabilityPolicy {
            promised_floor: KeepBound::Forever,
        },
        erasure: ErasurePolicy {
            privacy_ceiling: KeepBound::UntilCheckpoint,
            terminal_job_payload: mesh::PayloadRule::EraseTerminalAtCheckpoint,
        },
        lease: LeasePolicy { max_skew_ms: 0 },
    };
    let paths = authority.paths(MESH);
    paths.prepare().unwrap();
    let store = MeshStore::at_path_with_retention(paths.mesh_store_path(), policy).unwrap();
    let settings = ResidentSettings {
        tick_every: Duration::from_secs(1),
        maintenance_every: None,
        blob_gc_every: Duration::from_secs(1),
        retention: RetentionSettings::default(),
        bind: transport::BindIps::LOOPBACK,
        redial_ceiling: murm_sync::REDIAL_CEILING,
    };

    let resident = authority
        .bind_resident(MESH, store, settings, mesh::Accepted::default(), |space| {
            HostConfig::supervised(space)
        })
        .await
        .unwrap();
    // The settings' loopback bind reaches the endpoint (long-runs L2).
    let sockets = resident.transport().carrier().bound_sockets();
    assert!(
        !sockets.is_empty() && sockets.iter().all(|s| s.ip().is_loopback()),
        "a loopback resident holds {sockets:?}"
    );
    assert_eq!(
        resident.authority().host().me(),
        author.public_key()
    );
    resident.shutdown().await.unwrap();
}

/// A custody that knows its persona's master key and nothing else, as a
/// machine that holds no master (D41) knows it.
struct MasterOnly([u8; 32]);

impl MeshCustody for MasterOnly {
    fn master_public_key(&self) -> [u8; 32] {
        self.0
    }
    fn carrier_keypair(&self) -> Result<DeviceKeypair, CustodyError> {
        Err(CustodyError::Locked)
    }
    fn author_public_key(&self) -> Result<[u8; 32], CustodyError> {
        Err(CustodyError::Locked)
    }
    fn author_sign(&self, _: &[u8]) -> Result<[u8; 64], CustodyError> {
        Err(CustodyError::Locked)
    }
    fn documents(&self) -> Result<crate::mesh_custody::MeshDocuments, CustodyError> {
        Err(CustodyError::Locked)
    }
}

#[test]
fn the_personal_mesh_id_is_fixed_by_the_persona_alone() {
    // Computed apart: Ed25519 from a seed of 0x1e, its did:key, the
    // version 5 UUID, then blake3's derive_key under the context.
    const MASTER: &str = "acdb0e29743f0ccb8686d0a104cb96e05abefec1538765e7595869f7dc8c49aa";
    const ID: &str = "d215648e49f8eeb6f24901e47f0a8bb4f07930e40c5772fd9816da42008624ed";
    let directory = tempfile::tempdir().unwrap();
    InstalledAuthority::configure(directory.path(), ProfileId("research".into())).unwrap();

    let held = InstalledAuthority::open(directory.path(), released(0x1e), PROTECTION).unwrap();
    assert_eq!(hex(held.master_public_key()), MASTER);
    assert_eq!(hex(held.personal_mesh_id().unwrap()), ID);

    // A machine with no master finds the same mesh.
    let custody = Arc::new(MasterOnly(held.master_public_key()));
    let listed = InstalledAuthority::open_custody(directory.path(), custody, PROTECTION).unwrap();
    assert_eq!(hex(listed.personal_mesh_id().unwrap()), ID);
    assert!(matches!(
        listed.mesh_author_attestation(),
        Err(InstalledError::NotAttested)
    ));

    // Negative control: another persona is another mesh.
    let other = InstalledAuthority::open(directory.path(), released(0x1f), PROTECTION).unwrap();
    assert_ne!(hex(other.personal_mesh_id().unwrap()), ID);
}

#[test]
fn only_the_mesh_author_salt_is_released() {
    assert_eq!(
        InstalledAuthority::release_salts(),
        vec![MESH_AUTHOR_SALT.to_vec()]
    );
}

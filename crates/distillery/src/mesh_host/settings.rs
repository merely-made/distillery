// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The settings file a person writes for `distillery-host` (P6, D61, D62).
//!
//! TOML, because a person authors and reviews it. Unknown keys are refused.
//! Nothing here opens a socket or a vault: parsing and validating are the
//! whole job, so `--check` can print the effective settings on any machine.

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use insigne::document::did_key::public_key_from_did_key;
use mesh::{DevicePolicy, LeasePolicy, NetworkClass, ResourceId};
use serde::Deserialize;

use crate::mesh_host::delivery::DeliverySettings;

/// A settings failure, in words a person can act on.
#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    #[error("settings file {path}: {message}")]
    File { path: String, message: String },
    #[error("settings: {0}")]
    Invalid(String),
}

/// Everything `distillery-host` reads.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostSettings {
    /// Where this host keeps its private state.
    pub data_root: PathBuf,
    /// The mesh to join: 64 hex characters, the same on every device.
    /// Absent: the personal mesh of the persona this host speaks for, which
    /// needs no typing (persona document D56).
    #[serde(default)]
    pub mesh_id: Option<String>,
    /// `"wildcard"` (every interface) or `"loopback"` (this machine only).
    #[serde(default = "default_bind")]
    pub bind: String,
    /// The UDP port to listen on, so a peer's listed address survives a
    /// restart. Absent or 0 lets the system choose one each run.
    #[serde(default)]
    pub port: Option<u16>,
    /// The personas whose devices this host admits to its mesh (persona
    /// document D57, D65), each as its master key's `did:key:z6Mk...`. This
    /// host's own persona is always admitted. Empty: only its own.
    #[serde(default)]
    pub accept_personas: Vec<String>,
    pub identity: IdentitySettings,
    #[serde(default)]
    pub discovery: DiscoverySettings,
    #[serde(default)]
    pub courier: CourierSettings,
    #[serde(default)]
    pub lease: LeaseSettings,
    #[serde(default)]
    pub device: DeviceSettings,
    #[serde(default)]
    pub resident: ResidentToml,
}

fn default_bind() -> String {
    "wildcard".into()
}

/// Where the host's identity comes from.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IdentitySettings {
    /// The Personae profile name this installation speaks as. The
    /// custodian must speak as the same profile.
    pub profile: String,
    /// `"custodian"`: this device's keys from the installed custodian
    /// (persona document D52). `"seed-file"`, in builds with the
    /// `seed-identity` feature only: a master seed kept on this disk, for
    /// tests and fixtures.
    pub source: String,
    /// The custodian's endpoint. Absent: the configured one.
    #[serde(default)]
    pub endpoint: Option<String>,
    /// A name for this machine, used only if it has no device identity yet.
    #[serde(default)]
    pub device_name: Option<String>,
    /// How long connecting to the custodian, and each call after it, may
    /// take. Absent: 30 seconds.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// Whether a host started while the custodian is locked or absent stays
    /// up and waits for it (persona document D62). Absent: it waits.
    #[serde(default)]
    pub wait_for_custody: Option<bool>,
    /// How often a waiting host asks the custodian again. Absent: 5 seconds.
    #[serde(default)]
    pub retry_secs: Option<u64>,
    /// The seed file, for `"seed-file"`.
    #[serde(default)]
    pub path: Option<PathBuf>,
}

impl IdentitySettings {
    fn validate(&self) -> Result<(), SettingsError> {
        let bad = |m: &str| Err(SettingsError::Invalid(m.into()));
        if self.profile.trim().is_empty() {
            return bad("identity.profile is empty");
        }
        let custodian_keys = self.endpoint.is_some()
            || self.device_name.is_some()
            || self.timeout_secs.is_some()
            || self.wait_for_custody.is_some()
            || self.retry_secs.is_some();
        match self.source.as_str() {
            "custodian" if self.path.is_some() => {
                bad("identity.path belongs to source \"seed-file\"")
            },
            "custodian" if self.timeout_secs == Some(0) => bad("identity.timeout_secs is 0"),
            "custodian" if self.retry_secs == Some(0) => bad("identity.retry_secs is 0"),
            "custodian" => Ok(()),
            "seed-file" if !cfg!(feature = "seed-identity") => bad(
                "identity.source \"seed-file\" is for tests and fixtures, and this build reads no master seed; use \"custodian\"",
            ),
            "seed-file" if self.path.is_none() => bad("identity.path is needed for a seed-file"),
            "seed-file" if custodian_keys => {
                bad("identity.endpoint, device_name, timeout_secs, wait_for_custody and retry_secs belong to source \"custodian\"")
            },
            "seed-file" => Ok(()),
            other => Err(SettingsError::Invalid(format!(
                "identity.source {other:?} is not \"custodian\" or \"seed-file\""
            ))),
        }
    }

    /// Whether the identity is the installed custodian.
    pub fn is_custodian(&self) -> bool {
        self.source == "custodian"
    }

    /// How long a custody call may take.
    pub fn custody_timeout(&self) -> Duration {
        Duration::from_secs(self.timeout_secs.unwrap_or(30))
    }

    /// Whether a host the custodian does not answer at start waits for it.
    pub fn waits_for_custody(&self) -> bool {
        self.wait_for_custody.unwrap_or(true)
    }

    /// How often a waiting host asks again.
    pub fn custody_retry(&self) -> Duration {
        Duration::from_secs(self.retry_secs.unwrap_or(5))
    }
}

/// D62: peer finding is a setting.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiscoverySettings {
    /// Look for peers on the local network.
    #[serde(default = "yes")]
    pub mdns: bool,
    /// Known peers, by carrier key and address.
    #[serde(default)]
    pub peers: Vec<ListedPeer>,
    /// D71: the longest this host waits before it dials again a peer whose
    /// door refused it, in seconds.
    #[serde(default = "redial_ceiling_secs")]
    pub redial_ceiling_secs: u64,
}

impl Default for DiscoverySettings {
    fn default() -> Self {
        Self {
            mdns: true,
            peers: Vec::new(),
            redial_ceiling_secs: redial_ceiling_secs(),
        }
    }
}

fn yes() -> bool {
    true
}

fn redial_ceiling_secs() -> u64 {
    murm_sync::REDIAL_CEILING.as_secs()
}

/// One peer a person listed.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListedPeer {
    /// The peer's carrier key, the key its transport binds: 64 hex
    /// characters, printed by its `--check`.
    pub key: String,
    /// `host:port`, printed by its start-up line.
    pub addr: SocketAddr,
}

/// D57: how a delivery may run.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct CourierSettings {
    pub timeout_secs: u64,
    pub retries: u32,
    pub retry_wait_ms: u64,
    pub cancel_poll_ms: u64,
}

impl Default for CourierSettings {
    fn default() -> Self {
        let d = DeliverySettings::default();
        Self {
            timeout_secs: d.timeout.as_secs(),
            retries: d.retries,
            retry_wait_ms: d.retry_wait.as_millis() as u64,
            cancel_poll_ms: d.cancel_poll.as_millis() as u64,
        }
    }
}

impl CourierSettings {
    pub fn delivery(&self) -> DeliverySettings {
        DeliverySettings {
            timeout: Duration::from_secs(self.timeout_secs),
            retries: self.retries,
            retry_wait: Duration::from_millis(self.retry_wait_ms),
            cancel_poll: Duration::from_millis(self.cancel_poll_ms),
        }
    }
}

/// Lease terms this host applies when it reads other devices' leases.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LeaseSettings {
    /// Clock disagreement tolerated between devices, in milliseconds.
    pub max_skew_ms: u64,
}

impl Default for LeaseSettings {
    fn default() -> Self {
        Self {
            max_skew_ms: LeasePolicy::default().max_skew_ms,
        }
    }
}

/// The budget and the lending rules.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DeviceSettings {
    /// Memory this host offers to jobs, in MiB.
    pub memory_mib: u32,
    /// Whether this host offers a GPU.
    pub gpu: bool,
    pub max_concurrent_jobs: u32,
    pub min_idle_ms: u64,
    pub min_battery_pct: u8,
    pub max_thermal_c: u16,
    /// `"offline"`, `"metered"`, `"wifi"` or `"wired"`.
    pub min_network: String,
    pub reclaim_grace_ms: u64,
    /// Resource ids this host will run. Empty means every registered one.
    pub allowed_resources: Vec<String>,
}

impl Default for DeviceSettings {
    fn default() -> Self {
        Self {
            memory_mib: 4096,
            gpu: false,
            max_concurrent_jobs: 1,
            min_idle_ms: 0,
            min_battery_pct: 0,
            max_thermal_c: 0,
            min_network: "offline".into(),
            reclaim_grace_ms: 0,
            allowed_resources: Vec::new(),
        }
    }
}

impl DeviceSettings {
    pub fn policy(&self) -> Result<DevicePolicy, SettingsError> {
        let min_network = match self.min_network.as_str() {
            "offline" => NetworkClass::Offline,
            "metered" => NetworkClass::Metered,
            "wifi" => NetworkClass::Wifi,
            "wired" => NetworkClass::Wired,
            other => return Err(SettingsError::Invalid(format!("device.min_network {other:?}"))),
        };
        let mut allowed = BTreeSet::new();
        for raw in &self.allowed_resources {
            allowed.insert(ResourceId::parse(raw).map_err(|e| {
                SettingsError::Invalid(format!("device.allowed_resources {raw:?}: {e}"))
            })?);
        }
        Ok(DevicePolicy {
            min_idle_ms: self.min_idle_ms,
            min_battery_pct: self.min_battery_pct,
            max_thermal_c: self.max_thermal_c,
            min_network,
            max_concurrent_jobs: self.max_concurrent_jobs,
            allowed_resources: allowed,
            reclaim_grace_ms: self.reclaim_grace_ms,
            ..DevicePolicy::permissive()
        })
    }
}

/// The resident loop's cadences.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ResidentToml {
    pub tick_ms: u64,
    /// Checkpoint cadence in seconds; `0` leaves maintenance manual.
    pub maintenance_secs: u64,
    pub blob_gc_secs: u64,
    pub collect_after_checkpoint: bool,
}

impl Default for ResidentToml {
    fn default() -> Self {
        Self {
            tick_ms: 250,
            maintenance_secs: 60,
            blob_gc_secs: 60,
            collect_after_checkpoint: false,
        }
    }
}

impl HostSettings {
    /// Read and validate a settings file.
    pub fn load(path: &Path) -> Result<Self, SettingsError> {
        let file = |message: String| SettingsError::File {
            path: path.display().to_string(),
            message,
        };
        let text = std::fs::read_to_string(path).map_err(|e| file(e.to_string()))?;
        let settings: Self = toml::from_str(&text).map_err(|e| file(e.to_string()))?;
        settings.validate()?;
        Ok(settings)
    }

    /// Check every value that has a rule, so a bad file fails before anything
    /// binds.
    pub fn validate(&self) -> Result<(), SettingsError> {
        let bad = |m: String| Err(SettingsError::Invalid(m));
        self.mesh_id_bytes()?;
        self.accepted_personas()?;
        if self.bind != "wildcard" && self.bind != "loopback" {
            return bad(format!("bind {:?} is not \"wildcard\" or \"loopback\"", self.bind));
        }
        self.identity.validate()?;
        for peer in &self.discovery.peers {
            hex32(&peer.key, "discovery.peers key")?;
        }
        self.courier.delivery().validate().map_err(|m| SettingsError::Invalid(m.into()))?;
        if self.resident.tick_ms == 0 || self.resident.blob_gc_secs == 0 {
            return bad("resident.tick_ms and resident.blob_gc_secs must be above zero".into());
        }
        self.device.policy()?;
        Ok(())
    }

    /// The named mesh, or `None` for the persona's personal mesh.
    pub fn mesh_id_bytes(&self) -> Result<Option<[u8; 32]>, SettingsError> {
        self.mesh_id
            .as_deref()
            .map(|id| hex32(id, "mesh_id"))
            .transpose()
    }

    /// The master keys `accept_personas` names. A 64-hex entry is refused
    /// with a message naming the did:key form (D65).
    pub fn accepted_personas(&self) -> Result<Vec<[u8; 32]>, SettingsError> {
        self.accept_personas.iter().map(|entry| persona_key(entry)).collect()
    }

    pub fn loopback(&self) -> bool {
        self.bind == "loopback"
    }

    /// The fixed listen port, if one is set (0 means system-chosen).
    pub fn listen_port(&self) -> Option<u16> {
        self.port.filter(|p| *p != 0)
    }
}

/// A persona's master key from its `did:key`.
fn persona_key(entry: &str) -> Result<[u8; 32], SettingsError> {
    let entry = entry.trim();
    public_key_from_did_key(entry).map_err(|error| {
        let hex = entry.len() == 64 && entry.bytes().all(|b| b.is_ascii_hexdigit());
        SettingsError::Invalid(match hex {
            true => format!(
                "accept_personas {entry:?} is hex; name a persona by its master key's did:key, \"did:key:z6Mk...\", as a host prints it on its listening line"
            ),
            false => format!(
                "accept_personas {entry:?} is not a persona's did:key (\"did:key:z6Mk...\"): {error}"
            ),
        })
    })
}

/// 64 hex characters to 32 bytes.
pub fn hex32(text: &str, what: &str) -> Result<[u8; 32], SettingsError> {
    let text = text.trim();
    let bad = || SettingsError::Invalid(format!("{what} must be 64 hex characters"));
    if text.len() != 64 || !text.is_ascii() {
        return Err(bad());
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).map_err(|_| bad())?;
    }
    Ok(out)
}

pub fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: &str = r#"
data_root = "/tmp/x"
mesh_id = "0101010101010101010101010101010101010101010101010101010101010101"
[identity]
profile = "p"
source = "custodian"
"#;

    const SEED: &str = r#"
data_root = "/tmp/x"
mesh_id = "0101010101010101010101010101010101010101010101010101010101010101"
[identity]
profile = "p"
source = "seed-file"
path = "seed.hex"
"#;

    fn parse(text: &str) -> Result<HostSettings, SettingsError> {
        let s: HostSettings =
            toml::from_str(text).map_err(|e| SettingsError::Invalid(e.to_string()))?;
        s.validate()?;
        Ok(s)
    }

    #[test]
    fn a_minimal_file_gets_mdns_on_and_the_courier_defaults() {
        let s = parse(MIN).unwrap();
        assert!(s.discovery.mdns && s.discovery.peers.is_empty());
        assert_eq!(s.courier.delivery(), DeliverySettings::default());
        assert!(!s.loopback());
        assert_eq!(s.listen_port(), None);
        assert!(s.identity.is_custodian());
        assert_eq!((s.identity.endpoint, s.identity.device_name), (None, None));
    }

    #[test]
    fn a_listen_port_is_optional_and_zero_means_system_chosen() {
        assert_eq!(parse(&format!("port = 41234\n{MIN}")).unwrap().listen_port(), Some(41234));
        assert_eq!(parse(&format!("port = 0\n{MIN}")).unwrap().listen_port(), None);
        assert!(parse(&format!("port = 70000\n{MIN}")).is_err());
    }

    /// D71: the redial ceiling defaults to Murm's and a set value is carried
    /// into the resident settings.
    #[test]
    fn the_redial_ceiling_defaults_to_murms_and_a_set_value_is_carried() {
        let ceiling = |s: &HostSettings| crate::mesh_host::app::resident_settings(s).redial_ceiling;
        let s = parse(MIN).unwrap();
        assert_eq!(s.discovery.redial_ceiling_secs, 600);
        assert_eq!(ceiling(&s), murm_sync::REDIAL_CEILING);
        let set = parse(&format!("{MIN}\n[discovery]\nredial_ceiling_secs = 45")).unwrap();
        assert_eq!(ceiling(&set), Duration::from_secs(45));
    }

    #[test]
    fn unknown_keys_are_refused_at_every_level() {
        assert!(parse(&format!("{MIN}\nsurprise = 1")).is_err());
        assert!(parse(&format!("{MIN}\n[courier]\ntimeout_secs = 5\nretries = 1\nretry_wait_ms = 1\ncancel_poll_ms = 1\nextra = 2")).is_err());
        assert!(parse(&MIN.replace("source = \"custodian\"", "source = \"custodian\"\nnope = 1")).is_err());
    }

    #[test]
    fn bad_values_fail_before_anything_binds() {
        assert!(parse(&MIN.replace("0101", "zz01")).is_err());
        // No mesh named: the persona's personal mesh (D56).
        let unnamed = MIN.lines().filter(|line| !line.starts_with("mesh_id"));
        let unnamed = parse(&unnamed.collect::<Vec<_>>().join("\n")).unwrap();
        assert_eq!(unnamed.mesh_id_bytes().unwrap(), None);
        assert_eq!(parse(MIN).unwrap().mesh_id_bytes().unwrap(), Some([1; 32]));
        assert!(parse(&format!("{MIN}\n[discovery]\npeers = [{{ key = \"ab\", addr = \"127.0.0.1:1\" }}]")).is_err());
    }

    #[test]
    fn the_custodian_takes_an_endpoint_and_a_device_name_and_no_seed_path() {
        let full = MIN.replace(
            "source = \"custodian\"",
            "source = \"custodian\"\nendpoint = \"pipe-x\"\ndevice_name = \"desk\"",
        );
        let s = parse(&full).unwrap();
        assert_eq!(s.identity.endpoint.as_deref(), Some("pipe-x"));
        assert_eq!(s.identity.device_name.as_deref(), Some("desk"));
        assert_eq!(s.identity.custody_timeout(), Duration::from_secs(30));
        let slow = parse(&format!("{MIN}timeout_secs = 90\n")).unwrap();
        assert_eq!(slow.identity.custody_timeout(), Duration::from_secs(90));
        assert!(parse(&format!("{MIN}timeout_secs = 0\n")).is_err());
        assert!(parse(&format!("{MIN}path = \"seed.hex\"\n")).is_err());
        assert!(parse(&MIN.replace("custodian", "vault")).is_err());
    }

    /// D65: personas are named by did:key; hex is refused with a message
    /// naming the form.
    #[test]
    fn accepted_personas_are_did_keys_and_hex_is_refused() {
        let master = personae::Ed25519Keypair::from_seed([7; 32]).public_key().to_bytes();
        let did = insigne::document::did_key::did_key(&master);
        assert!(parse(MIN).unwrap().accepted_personas().unwrap().is_empty());
        let named = parse(&format!("accept_personas = [\"{did}\"]\n{MIN}")).unwrap();
        assert_eq!(named.accepted_personas().unwrap(), vec![master]);

        let hex = to_hex(&master);
        let error = parse(&format!("accept_personas = [\"{hex}\"]\n{MIN}")).unwrap_err();
        let said = error.to_string();
        assert!(said.contains("is hex") && said.contains("did:key:z6Mk"), "{said}");
        let error = parse(&format!("accept_personas = [\"{did}\", \"z6Mk\"]\n{MIN}")).unwrap_err();
        assert!(error.to_string().contains("is not a persona's did:key"), "{error}");
    }

    #[cfg(not(feature = "seed-identity"))]
    #[test]
    fn a_seed_file_is_refused_without_its_feature() {
        let error = parse(SEED).unwrap_err().to_string();
        assert!(error.contains("tests and fixtures"), "{error}");
    }

    #[cfg(feature = "seed-identity")]
    #[test]
    fn a_seed_file_needs_its_path_and_takes_no_custodian_keys() {
        assert!(!parse(SEED).unwrap().identity.is_custodian());
        assert!(parse(&SEED.replace("path = \"seed.hex\"\n", "")).is_err());
        assert!(parse(&format!("{SEED}endpoint = \"pipe-x\"\n")).is_err());
        assert!(parse(&format!("{SEED}timeout_secs = 5\n")).is_err());
        assert!(parse(&SEED.replace("path = \"seed.hex\"", "path = \"seed.hex\"\ntimeout_ms = 5")).is_err());
    }
}

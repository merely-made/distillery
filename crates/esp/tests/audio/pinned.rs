#![allow(dead_code)]

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub fn manifest_row(id: &str) -> Result<Value> {
    let manifest: Value = serde_json::from_str(esp::audio::AUDIO_MODELS_MANIFEST)?;
    manifest["models"]
        .as_array()
        .and_then(|rows| rows.iter().find(|row| row["id"] == id))
        .cloned()
        .with_context(|| format!("no row {id} in the audio manifest"))
}

pub fn artifact_file<'a>(row: &'a Value, role: &str) -> Result<&'a str> {
    row["artifacts"]
        .as_array()
        .and_then(|artifacts| artifacts.iter().find(|artifact| artifact["role"] == role))
        .and_then(|artifact| artifact["file"].as_str())
        .with_context(|| format!("no artifact with the role {role}"))
}

pub fn strings(row: &Value, key: &str) -> Vec<String> {
    row[key]
        .as_array()
        .map(|list| {
            list.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

pub fn assert_pinned(row: &Value, dir: &Path) -> Result<()> {
    for artifact in row["artifacts"].as_array().context("artifacts")? {
        let name = artifact["file"].as_str().context("file")?;
        let mut file = std::fs::File::open(dir.join(name)).with_context(|| name.to_string())?;
        ensure!(
            Some(file.metadata()?.len()) == artifact["bytes"].as_u64(),
            "{name} is not the pinned size"
        );
        let mut hasher = Sha256::new();
        let mut block = vec![0u8; 1 << 20];
        loop {
            let read = file.read(&mut block)?;
            if read == 0 {
                break;
            }
            hasher.update(&block[..read]);
        }
        let hash: String = hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        ensure!(
            Some(hash.as_str()) == artifact["sha256"].as_str(),
            "{name} is not the pinned file"
        );
    }
    Ok(())
}

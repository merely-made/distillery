// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Rows of `esp::audio::AUDIO_MODELS_MANIFEST` for the real-model tests, and the
//! check that the files in a directory are the ones a row pins.

// Each test crate that includes this file uses a different subset.
#![allow(dead_code)]

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Row `id` of the manifest.
pub fn manifest_row(id: &str) -> Result<Value> {
    let manifest: Value = serde_json::from_str(esp::audio::AUDIO_MODELS_MANIFEST)?;
    manifest["models"]
        .as_array()
        .and_then(|rows| rows.iter().find(|row| row["id"] == id))
        .cloned()
        .with_context(|| format!("no row {id} in the audio manifest"))
}

/// The file name of the row's first artifact with `role`.
pub fn artifact_file<'a>(row: &'a Value, role: &str) -> Result<&'a str> {
    row["artifacts"]
        .as_array()
        .and_then(|artifacts| artifacts.iter().find(|artifact| artifact["role"] == role))
        .and_then(|artifact| artifact["file"].as_str())
        .with_context(|| format!("no artifact with the role {role}"))
}

/// The list of strings at `key`.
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

/// Fails unless every artifact of `row` is in `dir` with the row's size and SHA-256.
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

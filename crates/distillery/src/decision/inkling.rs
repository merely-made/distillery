// Copyright 2026 Mark Alan Boykin
// SPDX-License-Identifier: MPL-2.0

//! Inkling 2 Mini as a decision provider (inkling-body P3, D21).
//!
//! The model's identity covers every byte of its weights file. The 19.5 GB file
//! is read once, in chunks, through eidetic's streaming hash at each load;
//! it is never held in memory whole.

use eidetic::{Hash, ManifestId};
use std::io::BufReader;
use std::path::Path;

/// Bytes the hash asks the file for at a time.
const CHUNK: usize = 16 << 20;

/// The id [`ManifestId::of_blob`] gives the bytes of the file at `path`,
/// computed by streaming it. Memory use is one chunk.
///
/// # Errors
/// When the file cannot be opened or read.
pub fn streamed_blob_id(path: &Path) -> std::io::Result<ManifestId> {
    let file = std::fs::File::open(path)?;
    Hash::from_reader(BufReader::with_capacity(CHUNK, file)).map(ManifestId::from_hash)
}

/// Load the Inkling checkpoint in `directory` onto the first discrete GPU, else the
/// first integrated one, and bind it to `render`. The prompt is taken literally. The provider's model
/// identity hashes the config and the whole weights file (streamed); the
/// placement the runtime bound is part of it. `acceptance` is the provider's
/// default rule for drafted tokens (inkling-body D46); a decision is greedy
/// and constrained, so rejection runs there as exact match (D45), and with
/// the drafter off any rule runs as off.
///
/// # Errors
/// When no discrete or integrated adapter would be bound, a file cannot be read, or the
/// model does not load.
#[cfg(feature = "inference-inkling")]
pub fn inkling_gpu_decider(
    directory: &Path,
    settings: &esp::infer::inkling::InklingSettings,
    acceptance: esp::infer::Acceptance,
    model_id: &str,
    render: super::ChatPrompt,
) -> Result<super::ModelDecider, super::DecideError> {
    use super::DecideError;
    use esp::infer::inkling::{Checkpoint, open_provider};
    let failed = |what: &str, error: std::io::Error| DecideError::Failed(format!("{what}: {error}"));
    let (device, facts) =
        crate::inference::best_gpu_inference_device().map_err(DecideError::Unsupported)?;
    let placement = format!("burn-wgpu on {facts}");
    let config = std::fs::read(directory.join("config.json")).map_err(|e| failed("config.json", e))?;
    let tokenizer =
        std::fs::read(directory.join("tokenizer.json")).map_err(|e| failed("tokenizer.json", e))?;
    let weights = streamed_blob_id(&Checkpoint::weights_path(directory)?)
        .map_err(|e| failed("weights file", e))?;
    let provider = open_provider(directory, settings, &device, model_id, &placement)?.with_acceptance(acceptance);
    let manifest = serde_json::to_vec(&[ManifestId::of_blob(&config), weights])
        .map_err(|error| DecideError::Failed(error.to_string()))?;
    super::ModelDecider::bind(
        provider,
        ManifestId::of_blob(&manifest),
        ManifestId::of_blob(&tokenizer),
        render,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_a_file_gives_the_id_of_its_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("blob");
        // Longer than one chunk, and not a multiple of one.
        let bytes: Vec<u8> = (0..CHUNK + 12_345).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(streamed_blob_id(&path).unwrap(), ManifestId::of_blob(&bytes));
        assert!(streamed_blob_id(&directory.path().join("absent")).is_err());
    }
}

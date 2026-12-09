// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! One way in for every separation architecture: say which one and where its files
//! are, and get the contract back.

use std::path::Path;

use super::Device;
use super::config::{Config, ConfigError};
use super::contract::SeparationModel;
use super::model::{BsRoformer, Precision};
use crate::audio::ModelFile;
use crate::audio::weights::{Weights, WeightsError};

const WEIGHTS: &str = "weights";
const CONFIG: &str = "config";

/// The separation architectures this module knows by name, whether or not this
/// build of esp contains them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Architecture {
    BsRoformer,
    HtDemucs,
}

impl Architecture {
    /// From the `architecture` of a row in
    /// [`AUDIO_MODELS_MANIFEST`](crate::audio::AUDIO_MODELS_MANIFEST):
    /// `"bs_roformer"` or `"htdemucs"`.
    #[must_use]
    pub fn from_manifest(name: &str) -> Option<Self> {
        match name {
            "bs_roformer" => Some(Self::BsRoformer),
            "htdemucs" => Some(Self::HtDemucs),
            _ => None,
        }
    }

    /// The name the manifest uses.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BsRoformer => "bs_roformer",
            Self::HtDemucs => "htdemucs",
        }
    }

    /// Whether this build of esp was compiled with the architecture.
    #[must_use]
    pub fn is_built(self) -> bool {
        match self {
            Self::BsRoformer => true,
            Self::HtDemucs => cfg!(feature = "audio-htdemucs"),
        }
    }
}

/// Why [`load`] returned no model.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    /// The architecture is known, and this build of esp leaves it out.
    #[error("{architecture} is not in this build of esp; it needs the `{feature}` feature")]
    NotBuilt {
        architecture: &'static str,
        feature: &'static str,
    },
    /// No entry of `files` has a role the architecture needs.
    #[error("no file with the role `{role}` was given")]
    MissingFile { role: &'static str },
    /// The architecture does not run in the precision asked for.
    #[error("{architecture} does not run in {precision:?} precision")]
    Precision {
        architecture: &'static str,
        precision: Precision,
    },
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Weights(#[from] WeightsError),
    /// The files were read, and describe a model this code cannot run.
    #[error("the model cannot be run: {0}")]
    Invalid(String),
}

/// Loads a separation model from its files onto the caller's device.
///
/// `files` are a manifest row's artifacts on disk, each with the row's `role` for
/// it. BS-RoFormer takes `"weights"` (the checkpoint, or the safetensors
/// [`convert_to_half`](super::convert_to_half) makes of it) and `"config"` (its
/// `.yaml`). Entries with other roles are ignored. No file is hashed here; checking
/// files against the manifest is the host's step, before this one.
///
/// `precision` is taken as given: an architecture that cannot run in it is an
/// error, never a silent change to another precision.
///
/// # Errors
///
/// If the architecture is not in this build, a file it needs is not among `files`,
/// it does not run in `precision`, or its config or weights cannot be read or
/// describe a model that cannot be run.
pub fn load(
    architecture: Architecture,
    files: &[ModelFile<'_>],
    precision: Precision,
    device: &Device,
) -> Result<Box<dyn SeparationModel>, LoadError> {
    match architecture {
        Architecture::BsRoformer => {
            let config = Config::open(file(files, CONFIG)?)?;
            runnable(&config)?;
            let weights = Weights::open(file(files, WEIGHTS)?)?;
            let model = BsRoformer::load(&weights, &config, precision, device)?;
            Ok(Box::new(model))
        },
        Architecture::HtDemucs => htdemucs(files, precision, device),
    }
}

#[cfg(feature = "audio-htdemucs")]
fn htdemucs(
    files: &[ModelFile<'_>],
    precision: Precision,
    device: &Device,
) -> Result<Box<dyn SeparationModel>, LoadError> {
    super::htdemucs::load_boxed(files, precision, device)
}

#[cfg(not(feature = "audio-htdemucs"))]
fn htdemucs(
    _: &[ModelFile<'_>],
    _: Precision,
    _: &Device,
) -> Result<Box<dyn SeparationModel>, LoadError> {
    Err(LoadError::NotBuilt {
        architecture: "htdemucs",
        feature: "audio-htdemucs",
    })
}

/// The first of `files` with `role`.
fn file<'a>(files: &[ModelFile<'a>], role: &'static str) -> Result<&'a Path, LoadError> {
    files
        .iter()
        .find(|file| file.role == role)
        .map(|file| file.path)
        .ok_or(LoadError::MissingFile { role })
}

fn invalid(what: String) -> Result<(), LoadError> {
    Err(LoadError::Invalid(what))
}

/// Refuses a config that would panic or never finish in the chunking, the STFT or
/// the model. [`Config::from_yaml`] does not check these, and hosts rely on that.
fn runnable(config: &Config) -> Result<(), LoadError> {
    let (n_fft, hop, chunk) = (config.stft_n_fft, config.stft_hop_length, config.chunk_size);
    let half_window = n_fft / 2;
    if config.sample_rate == 0 {
        return invalid("audio.sample_rate is 0".into());
    }
    if config.num_overlap == 0 || config.num_overlap > chunk {
        return invalid(format!(
            "num_overlap is {} and must be from 1 to the chunk size, {chunk}",
            config.num_overlap
        ));
    }
    if half_window == 0 || !n_fft.is_multiple_of(2) || chunk <= half_window {
        return invalid(format!(
            "stft_n_fft is {n_fft} and the chunk {chunk} frames: the window must be even \
             and the chunk longer than half of it"
        ));
    }
    if hop == 0 || hop > n_fft || chunk % hop > half_window {
        return invalid(format!(
            "stft_hop_length is {hop}: it must be from 1 to stft_n_fft ({n_fft}) and \
             leave at most half a window at the end of a chunk of {chunk}"
        ));
    }
    if config.num_stems == 0
        || config.heads == 0
        || config.dim_head == 0
        || !config.dim_head.is_multiple_of(2)
        || config.mask_estimator_depth == 0
    {
        return invalid(
            "num_stems, heads, dim_head and mask_estimator_depth must be positive, and \
             dim_head even"
                .into(),
        );
    }
    let bins = config
        .freqs_per_bands
        .iter()
        .copied()
        .try_fold(0usize, usize::checked_add);
    if config.freqs_per_bands.contains(&0) || bins != Some(half_window + 1) {
        return invalid(format!(
            "freqs_per_bands must have no empty band and add up to {} bins",
            half_window + 1
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The config of the tiny fixture in `tests/fixtures/roformer`.
    fn tiny_config() -> Config {
        Config {
            dim: 16,
            depth: 2,
            num_stems: 2,
            stem_names: vec!["stem 1".into(), "stem 2".into()],
            heads: 2,
            dim_head: 8,
            time_transformer_depth: 1,
            freq_transformer_depth: 1,
            freqs_per_bands: vec![2, 2, 4, 8, 17],
            mask_estimator_depth: 2,
            mlp_expansion_factor: 4,
            stft_n_fft: 64,
            stft_hop_length: 16,
            chunk_size: 496,
            num_overlap: 2,
            sample_rate: 44100,
        }
    }

    #[test]
    fn runnable_accepts_the_tiny_config() {
        assert!(runnable(&tiny_config()).is_ok());
    }

    #[test]
    fn runnable_refuses_each_unusable_setting() {
        let tiny = tiny_config;
        let broken = [
            Config {
                num_overlap: 0,
                ..tiny()
            },
            Config {
                num_overlap: 497,
                ..tiny()
            },
            Config {
                sample_rate: 0,
                ..tiny()
            },
            Config {
                chunk_size: 32,
                ..tiny()
            },
            Config {
                stft_hop_length: 0,
                ..tiny()
            },
            Config {
                freqs_per_bands: vec![2, 2],
                ..tiny()
            },
            Config {
                dim_head: 7,
                ..tiny()
            },
        ];
        for config in &broken {
            assert!(
                matches!(runnable(config), Err(LoadError::Invalid(_))),
                "{config:?}"
            );
        }
    }

    #[test]
    fn architecture_names_round_trip() {
        for architecture in [Architecture::BsRoformer, Architecture::HtDemucs] {
            assert_eq!(
                Architecture::from_manifest(architecture.as_str()),
                Some(architecture)
            );
        }
        assert_eq!(Architecture::from_manifest("parakeet_tdt"), None);
    }

    #[test]
    fn every_separation_row_names_a_known_architecture() {
        let manifest: serde_json::Value =
            serde_json::from_str(crate::audio::AUDIO_MODELS_MANIFEST).expect("models.json parses");
        let rows = manifest["models"].as_array().expect("models");
        let mut separation = 0;
        for row in rows.iter().filter(|row| row["task"] == "separation") {
            separation += 1;
            let name = row["architecture"].as_str().expect("architecture");
            assert!(Architecture::from_manifest(name).is_some(), "{name}");
        }
        assert!(separation > 0, "no separation row");
    }
}

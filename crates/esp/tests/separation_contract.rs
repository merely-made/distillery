// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The separation contract and loader on the tiny BS-RoFormer fixture: what a host
//! sees through `SeparationModel` and `load`.

#[path = "audio/compare.rs"]
mod compare;
#[path = "separation/reference.rs"]
mod reference;

use std::cell::{Cell, RefCell};

use anyhow::Result;
use esp::audio::separation::{
    Architecture, BsRoformer, Cancelled, Config, Device, LoadError, ModelFile, Precision,
    SeparateError, SeparationModel, StereoBuffer, Weights, load,
};
use safetensors::SafeTensors;

/// Largest relative error allowed on audio, in f32: 80 dB under the signal.
const AUDIO_LIMIT: f64 = 1e-4;

/// `reference::tiny_config()` as an MSST `.yaml`.
const TINY_YAML: &str = "
audio: {chunk_size: 496, sample_rate: 44100}
model:
  dim: 16
  depth: 2
  num_stems: 2
  stereo: true
  heads: 2
  dim_head: 8
  time_transformer_depth: 1
  freq_transformer_depth: 1
  freqs_per_bands: [2, 2, 4, 8, 17]
  mask_estimator_depth: 2
  stft_n_fft: 64
  stft_win_length: 64
  stft_hop_length: 16
inference: {num_overlap: 2}
";

/// The tiny checkpoint through the loader, with `yaml` as its config file.
fn load_tiny(yaml: &str) -> Result<Box<dyn SeparationModel>, LoadError> {
    let dir = tempfile::tempdir().expect("a directory");
    let config = dir.path().join("tiny.yaml");
    std::fs::write(&config, yaml).expect("the config is written");
    let checkpoint = reference::fixture("tiny.ckpt");
    load(
        Architecture::BsRoformer,
        &[
            ModelFile {
                role: "weights",
                path: &checkpoint,
            },
            ModelFile {
                role: "config",
                path: &config,
            },
        ],
        Precision::Full,
        &Device::flex(),
    )
}

/// The tiny model as its own type, from a config made by hand.
fn tiny_model(config: &Config) -> Result<BsRoformer> {
    let weights = Weights::open(reference::fixture("tiny.ckpt"))?;
    Ok(BsRoformer::load(
        &weights,
        config,
        Precision::Full,
        &Device::flex(),
    )?)
}

#[test]
fn the_yaml_describes_the_tiny_model() -> Result<()> {
    assert_eq!(
        format!("{:?}", Config::from_yaml(TINY_YAML)?),
        format!("{:?}", reference::tiny_config())
    );
    Ok(())
}

#[test]
fn the_loader_gives_the_model_behind_the_trait() -> Result<()> {
    let model = load_tiny(TINY_YAML)?;
    assert_eq!(model.sample_rate(), 44100);
    assert_eq!(model.stem_names(), ["stem 1", "stem 2"]);

    let bytes = std::fs::read(reference::fixture("tiny.safetensors"))?;
    let dump = SafeTensors::deserialize(&bytes)?;
    let (song, _) = reference::values(&dump, "song_1000_2")?;
    let (output, _) = reference::values(&dump, "stems_1000_2")?;
    let song = StereoBuffer::new(44100, reference::interleave(&song));
    let last = Cell::new(f32::NAN);
    let stems = model.separate(&song, &|done| last.set(done), &|| false)?;
    assert_eq!(stems.len(), 2);
    for (stem, expected) in stems.iter().zip(output.chunks_exact(output.len() / 2)) {
        assert_eq!(stem.frames(), 1000);
        let error = reference::error(&stem.samples, &reference::interleave(expected));
        assert!(error < AUDIO_LIMIT, "{error:e}");
    }
    assert_eq!(last.get(), 1.0);
    Ok(())
}

#[test]
fn a_wrong_sample_rate_is_an_error_through_the_trait_only() -> Result<()> {
    let model = tiny_model(&reference::tiny_config())?;
    let song = StereoBuffer::new(48_000, vec![0.1; 2000]);
    let calls = Cell::new(0);
    let progress = |_: f32| calls.set(calls.get() + 1);

    let checked = SeparationModel::separate(&model, &song, &progress, &|| false);
    assert_eq!(
        checked.err(),
        Some(SeparateError::SampleRate {
            expected: 44100,
            got: 48000
        })
    );
    assert_eq!(calls.get(), 0);

    // A plain call on the model's own type finds its inherent method, which does
    // not check: the error type is that method's.
    let unchecked: Result<Vec<StereoBuffer>, Cancelled> =
        model.separate(&song, &progress, &|| false);
    assert!(unchecked.is_ok());
    assert!(calls.get() > 0);
    Ok(())
}

#[test]
fn cancelling_through_the_trait() -> Result<()> {
    let model = load_tiny(TINY_YAML)?;
    let song = StereoBuffer::new(44100, vec![0.1; 2000]);
    let result = model.separate(&song, &|_| {}, &|| true);
    assert_eq!(result.err(), Some(SeparateError::Cancelled));
    Ok(())
}

#[test]
fn an_empty_buffer_gives_empty_stems_and_one_progress() -> Result<()> {
    let model = load_tiny(TINY_YAML)?;
    let calls = RefCell::new(Vec::new());
    let polls = Cell::new(0);
    let stems = model.separate(
        &StereoBuffer::new(44100, Vec::new()),
        &|done| calls.borrow_mut().push(done),
        &|| {
            polls.set(polls.get() + 1);
            false
        },
    )?;
    assert_eq!(stems.len(), 2);
    assert!(
        stems
            .iter()
            .all(|stem| stem.frames() == 0 && stem.sample_rate == 44100)
    );
    assert_eq!(*calls.borrow(), [1.0]);
    assert_eq!(polls.get(), 0);
    Ok(())
}

/// A config made by hand may list another number of names than the model has
/// stems; the model still gives one name for each buffer.
#[test]
fn a_model_names_every_buffer_whatever_the_config_lists() -> Result<()> {
    let config = Config {
        stem_names: vec!["only".into()],
        ..reference::tiny_config()
    };
    let model = tiny_model(&config)?;
    let model: &dyn SeparationModel = &model;
    assert_eq!(model.stem_names(), ["stem 1", "stem 2"]);
    for samples in [Vec::new(), vec![0.1; 400]] {
        let song = StereoBuffer::new(44100, samples);
        let stems = model.separate(&song, &|_| {}, &|| false)?;
        assert_eq!(stems.len(), model.stem_names().len());
    }
    Ok(())
}

#[test]
fn the_loader_refuses_a_config_that_cannot_run() {
    for (from, to) in [
        ("num_overlap: 2", "num_overlap: 0"),
        ("num_overlap: 2", "num_overlap: 497"),
        ("sample_rate: 44100", "sample_rate: 0"),
        ("chunk_size: 496", "chunk_size: 32"),
        ("stft_hop_length: 16", "stft_hop_length: 0"),
        ("[2, 2, 4, 8, 17]", "[2, 2]"),
    ] {
        let yaml = TINY_YAML.replace(from, to);
        assert_ne!(yaml, TINY_YAML, "{from}");
        // Hosts read such a config and check it themselves.
        assert!(Config::from_yaml(&yaml).is_ok(), "{to}");
        assert!(
            matches!(load_tiny(&yaml), Err(LoadError::Invalid(_))),
            "{to}"
        );
    }
}

#[test]
fn the_loader_names_a_missing_file() {
    let checkpoint = reference::fixture("tiny.ckpt");
    let result = load(
        Architecture::BsRoformer,
        &[ModelFile {
            role: "weights",
            path: &checkpoint,
        }],
        Precision::Full,
        &Device::flex(),
    );
    assert!(matches!(
        result,
        Err(LoadError::MissingFile { role: "config" })
    ));
}

#[test]
fn a_boxed_model_crosses_threads() -> Result<()> {
    let model = load_tiny(TINY_YAML)?;
    let rate = std::thread::spawn(move || model.sample_rate()).join();
    assert_eq!(rate.ok(), Some(44100));
    Ok(())
}

#[cfg(not(feature = "audio-htdemucs"))]
#[test]
fn htdemucs_is_named_and_not_built() {
    assert!(!Architecture::HtDemucs.is_built());
    let result = load(
        Architecture::HtDemucs,
        &[],
        Precision::Full,
        &Device::flex(),
    );
    assert!(matches!(result, Err(LoadError::NotBuilt { .. })));
}

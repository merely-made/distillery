// Copyright 2026 The Watershed contributors; changes copyright 2026 Mark Alan Boykin
// Ported from Watershed (https://github.com/edarbieto/watershed, 1046832), MIT OR
// Apache-2.0, taken under MIT; src/audio/separation/NOTICE.md carries its notices.
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The model against PyTorch's, layer by layer.
//!
//! Ported with the model from Watershed (see `src/audio/separation/NOTICE.md`).
//! The tiny model runs everywhere, on the CPU; its fixtures were made by
//! Watershed's `tools/reference/make_tiny_fixture.py`. The real one needs the
//! checkpoint, its `.yaml` and a PyTorch dump of one chunk (Watershed's
//! `tools/reference/dump_tensors.py`) in `ESP_ROFORMER_DIR`:
//!
//! ```sh
//! ESP_ROFORMER_DIR=/path cargo test --release -p esp --features audio-separation-wgpu \
//!   --test separation_parity -- --ignored --nocapture --test-threads=1
//! ```

#[path = "audio/compare.rs"]
mod compare;
#[path = "audio/pinned.rs"]
mod pinned;
#[path = "separation/reference.rs"]
mod reference;

use std::path::Path;

use anyhow::Result;
use esp::audio::separation::{
    BsRoformer, Cancelled, Config, Device, Precision, StereoBuffer, Stft, Weights, convert_to_half,
};
use reference::{fixture, interleave, tiny_config};
use safetensors::SafeTensors;
use sha2::{Digest, Sha256};

/// Largest relative error allowed per layer in f32.
const LIMIT: f64 = 1e-3;

/// Largest relative error allowed on audio, in f32: 80 dB under the signal.
const AUDIO_LIMIT: f64 = 1e-4;

/// SHA-256 of the f16 conversion of `tiny.ckpt`. `convert_to_half` promises an
/// output that depends only on the checkpoint, so this value holds across builds.
const TINY_HALF_SHA256: &str = "6e623b13e7e758d263a2339d5f2afb2e235a8237bfa63006585eaba795feaf10";

fn check(checkpoint: &Path, dump: &Path, config: &Config, device: &Device) -> Result<()> {
    let weights = Weights::open(checkpoint)?;
    let model = BsRoformer::load(&weights, config, Precision::Full, device)?;
    let bytes = std::fs::read(dump)?;
    let dump = SafeTensors::deserialize(&bytes)?;

    let errors = reference::layer_errors(&model, &dump, config.num_stems, device)?;
    for (name, error) in &errors {
        println!("{name:>12}: {error:.2e}");
    }
    // The band split, a time and a frequency transformer per block, the norm, the masks.
    assert_eq!(errors.len(), 3 + 2 * config.depth);
    let over: Vec<_> = errors
        .iter()
        .filter(|(_, e)| e.is_nan() || *e > LIMIT)
        .collect();
    assert!(over.is_empty(), "over {LIMIT:e}: {over:?}");
    Ok(())
}

#[test]
fn tiny_model_matches_pytorch() -> Result<()> {
    check(
        &fixture("tiny.ckpt"),
        &fixture("tiny.safetensors"),
        &tiny_config(),
        &Device::flex(),
    )
}

fn tiny_model(config: &Config) -> Result<BsRoformer> {
    let weights = Weights::open(fixture("tiny.ckpt"))?;
    Ok(BsRoformer::load(
        &weights,
        config,
        Precision::Full,
        &Device::flex(),
    )?)
}

#[test]
fn stft_matches_torch() -> Result<()> {
    let bytes = std::fs::read(fixture("tiny.safetensors"))?;
    let dump = SafeTensors::deserialize(&bytes)?;
    let (audio, _) = reference::values(&dump, "audio")?;
    let (expected, shape) = reference::values(&dump, "stft")?;
    let [_, freqs, frames, _] = shape.as_slice().try_into()?;

    let stft = Stft::new(64, 16);
    let (left, right) = audio.split_at(audio.len() / 2);
    let spectra = [stft.forward(left), stft.forward(right)];
    assert_eq!(stft.freqs() * 2, freqs);
    assert_eq!(stft.frames(left.len()), frames);

    let mut got = Vec::with_capacity(expected.len());
    for freq in 0..stft.freqs() {
        for spectrum in &spectra {
            for frame in 0..frames {
                let bin = spectrum[frame * stft.freqs() + freq];
                got.extend([bin.re, bin.im]);
            }
        }
    }
    let error = reference::error(&got, &expected);
    assert!(error < AUDIO_LIMIT, "{error:e}");
    Ok(())
}

/// The whole chunk: STFT, masks, zeroed DC and inverse STFT, against the model's output.
#[test]
fn chunk_matches_pytorch() -> Result<()> {
    let config = tiny_config();
    let model = tiny_model(&config)?;
    let bytes = std::fs::read(fixture("tiny.safetensors"))?;
    let dump = SafeTensors::deserialize(&bytes)?;
    let (audio, _) = reference::values(&dump, "audio")?;
    let (output, _) = reference::values(&dump, "output")?;

    let stems = model.separate_chunk(&interleave(&audio));
    assert_eq!(stems.len(), config.num_stems);
    let per_stem = output.len() / config.num_stems;
    for (stem, expected) in stems.iter().zip(output.chunks_exact(per_stem)) {
        let error = reference::error(stem, &interleave(expected));
        assert!(error < AUDIO_LIMIT, "{error:e}");
    }
    Ok(())
}

/// Whole songs against MSST's `demix`. The cases are explained in
/// `tools/reference/make_tiny_fixture.py`.
#[test]
fn songs_match_demix() -> Result<()> {
    let bytes = std::fs::read(fixture("tiny.safetensors"))?;
    let dump = SafeTensors::deserialize(&bytes)?;

    for (length, num_overlap) in [(200, 2), (400, 2), (1000, 2), (1000, 4), (992, 1)] {
        let config = Config {
            num_overlap,
            ..tiny_config()
        };
        let model = tiny_model(&config)?;
        let (song, _) = reference::values(&dump, &format!("song_{length}_{num_overlap}"))?;
        let (output, _) = reference::values(&dump, &format!("stems_{length}_{num_overlap}"))?;

        let song = StereoBuffer::new(44100, interleave(&song));
        let stems = model.separate(&song, &|_| {}, &|| false)?;
        assert_eq!(stems.len(), config.num_stems);
        let per_stem = output.len() / config.num_stems;
        for (stem, expected) in stems.iter().zip(output.chunks_exact(per_stem)) {
            assert_eq!(stem.frames(), length);
            let error = reference::error(&stem.samples, &interleave(expected));
            assert!(error < AUDIO_LIMIT, "{length}, {num_overlap}: {error:e}");
        }
    }
    Ok(())
}

#[test]
fn cancelling_stops_before_the_next_chunk() -> Result<()> {
    let config = tiny_config();
    let model = tiny_model(&config)?;
    let song = StereoBuffer::new(44100, vec![0.1; 2000]);
    let polls = std::cell::Cell::new(0);
    let chunks = std::cell::Cell::new(0);
    let result = model.separate(&song, &|_| chunks.set(chunks.get() + 1), &|| {
        polls.set(polls.get() + 1);
        polls.get() > 2
    });
    assert_eq!(result.err(), Some(Cancelled));
    assert_eq!(chunks.get(), 2);
    Ok(())
}

/// Fails if the band split goes to f16 with PyTorch's epsilon: silence then gives NaN.
#[test]
fn quiet_input_stays_finite_in_f16() -> Result<()> {
    let device = Device::flex();
    let config = tiny_config();
    let weights = Weights::open(fixture("tiny.ckpt"))?;
    let model = BsRoformer::load(&weights, &config, Precision::Half, &device)?;
    let bytes = std::fs::read(fixture("tiny.safetensors"))?;
    let dump = SafeTensors::deserialize(&bytes)?;

    for gain in [0.0, 1e-3, 1e-5] {
        let masks = reference::floats(model.forward(reference::stft(&dump, &device)? * gain));
        assert!(masks.iter().all(|v| v.is_finite()), "input × {gain}");
    }
    Ok(())
}

/// Fails if the converted file stores in f16 a weight that the model keeps in f32.
#[test]
fn converted_weights_give_the_same_masks_in_f16() -> Result<()> {
    let device = Device::flex();
    let config = tiny_config();
    let dir = std::env::temp_dir().join(format!("esp-roformer-convert-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let (first, second) = (dir.join("a.safetensors"), dir.join("b.safetensors"));
    convert_to_half(&fixture("tiny.ckpt"), &first)?;
    convert_to_half(&fixture("tiny.ckpt"), &second)?;
    assert_eq!(std::fs::read(&first)?, std::fs::read(&second)?);

    let bytes = std::fs::read(fixture("tiny.safetensors"))?;
    let dump = SafeTensors::deserialize(&bytes)?;
    let masks = |path: &Path| -> Result<Vec<f32>> {
        let model = BsRoformer::load(&Weights::open(path)?, &config, Precision::Half, &device)?;
        Ok(reference::floats(
            model.forward(reference::stft(&dump, &device)?),
        ))
    };
    let expected = masks(&fixture("tiny.ckpt"))?;
    let got = masks(&first)?;

    // Exactly the weights the model keeps in f32 are stored in f32. The rule is
    // restated here on purpose: the test must not borrow the predicate it checks.
    let converted = std::fs::read(&first)?;
    for (name, view) in SafeTensors::deserialize(&converted)?.iter() {
        let stays = name.starts_with("band_split.") || name.ends_with(".rotary_embed.freqs");
        let stored = if stays {
            safetensors::Dtype::F32
        } else {
            safetensors::Dtype::F16
        };
        assert_eq!(view.dtype(), stored, "{name}");
    }
    // The conversion's doc comment says the output's hash can be known in advance:
    // a change to any byte it writes for the tiny checkpoint fails here.
    let hash: String = Sha256::digest(&converted)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(hash, TINY_HALF_SHA256);
    std::fs::remove_dir_all(&dir)?;
    assert!(
        expected
            .iter()
            .zip(&got)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    Ok(())
}

#[test]
#[should_panic(expected = "lengths differ")]
fn a_short_result_is_not_scored() {
    reference::error(&[1.0], &[1.0, 2.0]);
}

/// A reference stem under this share of the mix's RMS (40 dB down) is near silence.
/// In the dump of 2026-12-08 vocals, guitar and piano are 88 to 100 dB under the mix:
/// their audio is held to the mix, and to the stem itself only by a coarser bound,
/// since the stem's own RMS is small to divide by.
const QUIET_STEM: f64 = 1e-2;

/// What each stem of a real-model run is held to.
struct StemLimits {
    /// Relative error of the stem's masks alone.
    masks: f64,
    /// RMS of the audio's error over the mix's RMS.
    of_mix: f64,
    /// RMS of the audio's error over the stem's own RMS, for a stem at or above
    /// `QUIET_STEM`.
    own: f64,
    /// The same for a stem under `QUIET_STEM`.
    quiet_own: f64,
}

/// Largest relative error allowed on one stem's masks in f32. An identity check,
/// far looser than `LIMIT`: another stem's estimator gives an error near 1, while
/// the quietest stems' masks (RMS near 1e-4) are too small for a tight bound.
const STEM_MASK_LIMIT: f64 = 5e-2;

/// The stems in f32. Measured on 2026-12-08, on the machine and backend named at
/// `HALF_MASK_LIMIT`: masks at most 5.20e-6 (piano); audio at most 3.33e-6 of the mix
/// (other), 5.87e-6 of the stem for the three stems that sound (drums) and 9.44e-5
/// for the three that do not (vocals).
const FULL_STEMS: StemLimits = StemLimits {
    masks: STEM_MASK_LIMIT,
    of_mix: AUDIO_LIMIT,
    own: AUDIO_LIMIT,
    quiet_own: 1e-3,
};

/// Largest relative error allowed on all masks together in f16.
///
/// Measured 1.20e-3 on 2026-12-08, the same to three digits in every run, on an
/// Apple M4's integrated GPU through `burn/wgpu` (Burn 0.23.0-pre.3; the WGSL path,
/// not the Metal and Vulkan backends Watershed measured). The bound is 2.5 times
/// the measurement, as is each f16 bound below: a doubled error still passes, a
/// tripled one fails. The factor is margin for another adapter's f16 rounding; no
/// other GPU was measured. The bound equals the figure `BsRoformer::load` documents
/// for `Precision::Half`, so a result over it would also break that promise.
const HALF_MASK_LIMIT: f64 = 3e-3;

/// The stems in f16: each bound is 2.5 times the worst figure of the same runs,
/// rounded to two digits. Measured: masks at most 6.04e-3 (piano); audio at most
/// 5.13e-4 of the mix (bass), 1.12e-3 of the stem for the three stems that sound
/// (drums) and 1.10e-2 for the three that do not (vocals).
///
/// The bounds on vocals, guitar and piano show that each output is the right stem
/// and stays near silence. How those stems sound in f16 is not established by this
/// dump: in its chunk all three are near silence.
const HALF_STEMS: StemLimits = StemLimits {
    masks: 1.5e-2,
    of_mix: 1.3e-3,
    own: 2.8e-3,
    quiet_own: 2.8e-2,
};

/// One real-model test at a time: each holds the 2 GB dump and the model.
static REAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct RealRun {
    depth: usize,
    /// Each traced layer, then all masks together, as `reference::layer_errors` gives them.
    layers: Vec<(String, f64)>,
    stem_masks: Vec<f64>,
    audio: Vec<reference::StemAudio>,
}

#[cfg(feature = "audio-separation-wgpu")]
fn real_device() -> Device {
    Device::wgpu(burn::tensor::DeviceKind::DefaultDevice)
}

#[cfg(not(feature = "audio-separation-wgpu"))]
fn real_device() -> Device {
    Device::flex()
}

fn real_run(precision: Precision) -> Result<RealRun> {
    let _one_at_a_time = REAL.lock().unwrap_or_else(|e| e.into_inner());
    let dir = std::path::PathBuf::from(std::env::var("ESP_ROFORMER_DIR")?);
    let row = pinned::manifest_row("bs-roformer-sw")?;
    pinned::assert_pinned(&row, &dir)?;
    let config = Config::open(dir.join(pinned::artifact_file(&row, "config")?))?;
    assert_eq!(config.stem_names, pinned::strings(&row, "stems"));
    assert_eq!(
        Some(u64::from(config.sample_rate)),
        row["sample_rate"].as_u64()
    );

    let device = real_device();
    println!(
        "{precision:?} on {device:?}; f16 on this device: {}",
        device.supports_dtype(burn::tensor::DType::F16)
    );
    let weights = Weights::open(dir.join(pinned::artifact_file(&row, "weights")?))?;
    let model = BsRoformer::load(&weights, &config, precision, &device)?;
    let bytes = std::fs::read(dir.join("chunk.safetensors"))?;
    let dump = SafeTensors::deserialize(&bytes)?;

    let reference::Traced { layers, stem_masks } =
        reference::traced_errors(&model, &dump, config.num_stems, &device)?;
    for (name, error) in &layers {
        println!("{name:>12}: {error:.2e}");
    }
    let audio = reference::chunk_errors(&model, &dump, config.num_stems)?;
    assert_eq!(stem_masks.len(), config.num_stems);
    assert_eq!(audio.len(), config.num_stems);
    for ((name, masks), stem) in config.stem_names.iter().zip(&stem_masks).zip(&audio) {
        println!(
            "{name:>12}: masks {masks:.2e}; audio {:.2e} of the stem, {:.2e} of the mix; \
             the stem is {:.2e} of the mix",
            stem.own, stem.of_mix, stem.level
        );
    }
    Ok(RealRun {
        depth: config.depth,
        layers,
        stem_masks,
        audio,
    })
}

/// Every stem's masks and audio against the limits of one precision.
fn assert_stems(run: &RealRun, limits: &StemLimits) {
    for (stem, (masks, audio)) in run.stem_masks.iter().zip(&run.audio).enumerate() {
        assert!(*masks < limits.masks, "masks of stem {stem}: {masks:e}");
        assert!(
            audio.of_mix < limits.of_mix,
            "stem {stem} of the mix: {:e}",
            audio.of_mix
        );
        let own = if audio.level >= QUIET_STEM {
            limits.own
        } else {
            limits.quiet_own
        };
        assert!(
            audio.own < own,
            "stem {stem}: {:e}, over {own:e}",
            audio.own
        );
    }
}

/// A near-silent stem that comes out as another one is a small share of the mix,
/// so only its error against itself can fail it.
#[test]
#[should_panic(expected = "stem 0: 1.4e0")]
fn a_swapped_quiet_stem_is_not_passed() {
    let run = RealRun {
        depth: 0,
        layers: Vec::new(),
        stem_masks: vec![1e-3],
        audio: vec![reference::StemAudio {
            level: 1e-5,
            own: 1.4,
            of_mix: 1.4e-5,
        }],
    };
    assert_stems(&run, &HALF_STEMS);
}

#[test]
#[ignore = "needs the real checkpoint and a PyTorch dump in ESP_ROFORMER_DIR"]
fn real_model_matches_pytorch() -> Result<()> {
    let run = real_run(Precision::Full)?;
    // The band split, a time and a frequency transformer per block, the norm, the masks.
    assert_eq!(run.layers.len(), 3 + 2 * run.depth);
    let over: Vec<_> = run
        .layers
        .iter()
        .filter(|(_, e)| e.is_nan() || *e > LIMIT)
        .collect();
    assert!(over.is_empty(), "over {LIMIT:e}: {over:?}");
    assert_stems(&run, &FULL_STEMS);
    Ok(())
}

#[test]
#[ignore = "needs the real checkpoint and a PyTorch dump in ESP_ROFORMER_DIR"]
fn real_model_in_half_stays_near_pytorch() -> Result<()> {
    let run = real_run(Precision::Half)?;
    assert_eq!(run.layers.len(), 3 + 2 * run.depth);
    // The layers between drift further in f16 (up to 1.2e-2 where the masks are
    // 1.2e-3), so they are printed and only required to be numbers. The masks are
    // what `Precision::Half` is documented by, and the audio is what is heard.
    assert!(
        run.layers.iter().all(|(_, e)| e.is_finite()),
        "{:?}",
        run.layers
    );
    let masks = run.layers.last().expect("the masks come last").1;
    assert!(masks < HALF_MASK_LIMIT, "masks: {masks:e}");
    assert_stems(&run, &HALF_STEMS);
    Ok(())
}

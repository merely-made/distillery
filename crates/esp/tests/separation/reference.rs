// Copyright 2026 The Watershed contributors; changes copyright 2026 Mark Alan Boykin
// Ported from Watershed (https://github.com/edarbieto/watershed, 1046832), MIT OR
// Apache-2.0, taken under MIT; src/audio/separation/NOTICE.md carries its notices.
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Compares the model with PyTorch's, from a dump of `tools/reference/dump_tensors.py`.

// Each test crate that includes this file uses a different subset.
#![allow(dead_code)]

use std::path::Path;

use anyhow::Result;
use burn::prelude::*;
use burn::tensor::TensorData;
use esp::audio::separation::{BsRoformer, Config};
use safetensors::SafeTensors;

pub use crate::compare::{error, error_against, floats, rms, values};

/// As in `tools/reference/make_tiny_fixture.py`.
pub fn tiny_config() -> Config {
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

pub fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/roformer")
        .join(name)
}

/// (channels, time) stored planar, as interleaved stereo.
pub fn interleave(planar: &[f32]) -> Vec<f32> {
    let (left, right) = planar.split_at(planar.len() / 2);
    left.iter().zip(right).flat_map(|(l, r)| [*l, *r]).collect()
}

/// The model's input.
pub fn stft(dump: &SafeTensors, device: &Device) -> Result<Tensor<4>> {
    let (values, shape) = values(dump, "stft")?;
    let shape: [usize; 4] = shape.as_slice().try_into()?;
    Ok(Tensor::from_data(TensorData::new(values, shape), device))
}

/// The model's traced run against the dump's.
pub struct Traced {
    /// The relative error of each layer's output, in order, then of all masks together.
    pub layers: Vec<(String, f64)>,
    /// The relative error of each stem's masks alone.
    pub stem_masks: Vec<f64>,
}

/// The relative error of each layer's output and of the masks, together and stem by
/// stem.
pub fn traced_errors(
    model: &BsRoformer,
    dump: &SafeTensors,
    stems: usize,
    device: &Device,
) -> Result<Traced> {
    let input = stft(dump, device)?;
    let [_, freqs, frames, _] = input.dims();
    let mut errors = Vec::new();
    let masks = floats(model.forward_traced(input, &mut |name, tensor| {
        let (reference, _) = values(dump, name).expect("in the dump");
        errors.push((name.to_string(), error(&floats(tensor), &reference)));
    }));

    // PyTorch's masks are (time, frequency * 2), ours (frequency, time, 2).
    let mut reference = Vec::with_capacity(masks.len());
    for stem in 0..stems {
        let (mask, _) = values(dump, &format!("mask_{stem}"))?;
        for f in 0..freqs {
            for t in 0..frames {
                reference.extend_from_slice(&mask[(t * freqs + f) * 2..][..2]);
            }
        }
    }
    let per_stem = masks.len() / stems;
    let stem_masks = masks
        .chunks_exact(per_stem)
        .zip(reference.chunks_exact(per_stem))
        .map(|(got, expected)| error(got, expected))
        .collect();
    errors.push(("masks".to_string(), error(&masks, &reference)));
    Ok(Traced {
        layers: errors,
        stem_masks,
    })
}

/// The relative error of each layer's output, in order, and last of the masks.
pub fn layer_errors(
    model: &BsRoformer,
    dump: &SafeTensors,
    stems: usize,
    device: &Device,
) -> Result<Vec<(String, f64)>> {
    Ok(traced_errors(model, dump, stems, device)?.layers)
}

/// One stem of the dump's chunk against PyTorch's.
pub struct StemAudio {
    /// The reference stem's RMS over the mix's RMS.
    pub level: f64,
    /// RMS of the difference over the reference stem's RMS.
    pub own: f64,
    /// RMS of the difference over the mix's RMS.
    pub of_mix: f64,
}

/// The dump's chunk through the whole model (STFT, masks, zeroed DC, inverse STFT)
/// against its `output`, stem by stem.
pub fn chunk_errors(
    model: &BsRoformer,
    dump: &SafeTensors,
    stems: usize,
) -> Result<Vec<StemAudio>> {
    let (audio, _) = values(dump, "audio")?;
    let (output, _) = values(dump, "output")?;
    let mix = interleave(&audio);
    let mix_rms = rms(&mix);
    let got = model.separate_chunk(&mix);
    anyhow::ensure!(
        got.len() == stems,
        "{} stems came out, not {stems}",
        got.len()
    );
    Ok(got
        .iter()
        .zip(output.chunks_exact(output.len() / stems))
        .map(|(stem, expected)| {
            let expected = interleave(expected);
            StemAudio {
                level: rms(&expected) / mix_rms,
                own: error(stem, &expected),
                of_mix: error_against(stem, &expected, mix_rms),
            }
        })
        .collect())
}

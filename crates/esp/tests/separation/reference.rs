#![allow(dead_code)]

use std::path::Path;

use anyhow::Result;
use burn::prelude::*;
use burn::tensor::TensorData;
use esp::audio::separation::{BsRoformer, Config};
use safetensors::SafeTensors;

pub use crate::compare::{error, error_against, floats, rms, values};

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

pub fn interleave(planar: &[f32]) -> Vec<f32> {
    let (left, right) = planar.split_at(planar.len() / 2);
    left.iter().zip(right).flat_map(|(l, r)| [*l, *r]).collect()
}

pub fn stft(dump: &SafeTensors, device: &Device) -> Result<Tensor<4>> {
    let (values, shape) = values(dump, "stft")?;
    let shape: [usize; 4] = shape.as_slice().try_into()?;
    Ok(Tensor::from_data(TensorData::new(values, shape), device))
}

pub struct Traced {
    pub layers: Vec<(String, f64)>,
    pub stem_masks: Vec<f64>,
}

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

pub fn layer_errors(
    model: &BsRoformer,
    dump: &SafeTensors,
    stems: usize,
    device: &Device,
) -> Result<Vec<(String, f64)>> {
    Ok(traced_errors(model, dump, stems, device)?.layers)
}

pub struct StemAudio {
    pub level: f64,
    pub own: f64,
    pub of_mix: f64,
}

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

use std::path::Path;

use burn::prelude::*;
use burn::tensor::DType;
use super::{Chunking, Stft};

use super::config::Config;
use super::layers::{BandSplit, MaskEstimator, RmsNorm, Rotary, Transformer};
use crate::audio::weights::{Source, Weights, WeightsError, convert_to_half_with};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    Full,
    Half,
}

pub(crate) fn stays_f32(name: &str) -> bool {
    name.starts_with("band_split.") || name.ends_with(".rotary_embed.freqs")
}

pub fn convert_to_half(checkpoint: &Path, out: &Path) -> Result<(), WeightsError> {
    convert_to_half_with(checkpoint, out, stays_f32)
}

pub struct BsRoformer {
    band_split: BandSplit,
    layers: Vec<(Transformer, Transformer)>,
    final_norm: RmsNorm,
    pub(crate) mask_estimators: Vec<MaskEstimator>,
    time_freqs: Vec<f32>,
    freq_freqs: Vec<f32>,
    bands: usize,
    dtype: DType,
    pub(crate) stft: Stft,
    pub(crate) chunking: Chunking,
    pub(crate) device: Device,
    pub(crate) stem_names: Vec<String>,
    pub(crate) sample_rate: u32,
}

impl BsRoformer {
    pub fn load(
        weights: &Weights,
        config: &Config,
        precision: Precision,
        device: &Device,
    ) -> Result<Self, WeightsError> {
        let source = |dtype| Source {
            weights,
            device,
            dtype,
        };
        let dtype = match precision {
            Precision::Full => DType::F32,
            Precision::Half => DType::F16,
        };
        let inner = source(dtype);
        let stem_names = if config.stem_names.len() == config.num_stems {
            config.stem_names.clone()
        } else {
            (1..=config.num_stems)
                .map(|n| format!("stem {n}"))
                .collect()
        };
        let layers = (0..config.depth)
            .map(|i| {
                let time = format!("layers.{i}.0");
                let freq = format!("layers.{i}.1");
                Ok((
                    Transformer::load(&inner, &time, config.time_transformer_depth, config)?,
                    Transformer::load(&inner, &freq, config.freq_transformer_depth, config)?,
                ))
            })
            .collect::<Result<_, WeightsError>>()?;
        Ok(Self {
            band_split: BandSplit::load(&source(DType::F32), config)?,
            layers,
            final_norm: RmsNorm::load(&inner, "final_norm")?,
            mask_estimators: (0..config.num_stems)
                .map(|stem| MaskEstimator::load(&inner, stem, config))
                .collect::<Result<_, _>>()?,
            time_freqs: weights.read("layers.0.0.layers.0.0.rotary_embed.freqs")?.0,
            freq_freqs: weights.read("layers.0.1.layers.0.0.rotary_embed.freqs")?.0,
            bands: config.freqs_per_bands.len(),
            dtype,
            stft: Stft::new(config.stft_n_fft, config.stft_hop_length),
            chunking: Chunking {
                size: config.chunk_size,
                overlap: config.num_overlap,
            },
            device: device.clone(),
            stem_names,
            sample_rate: config.sample_rate,
        })
    }

    pub fn forward(&self, stft: Tensor<4>) -> Tensor<5> {
        self.forward_traced(stft, &mut |_, _| {})
    }

    pub fn forward_traced(
        &self,
        stft: Tensor<4>,
        trace: &mut dyn FnMut(&str, Tensor<4>),
    ) -> Tensor<5> {
        let [batch, freqs, frames, _] = stft.dims();
        let device = stft.device();
        let x = stft.swap_dims(1, 2).reshape([batch, frames, freqs * 2]);

        let x = self.band_split.forward(x);
        trace("band_split", x.clone());

        let [_, _, _, dim] = x.dims();
        let time_rotary = Rotary::new(&self.time_freqs, frames, &device, self.dtype);
        let freq_rotary = Rotary::new(&self.freq_freqs, self.bands, &device, self.dtype);

        let mut x = x.cast(self.dtype);
        for (i, (time, freq)) in self.layers.iter().enumerate() {
            let y = x.swap_dims(1, 2).reshape([batch * self.bands, frames, dim]);
            let y: Tensor<4> = time
                .forward(y, &time_rotary)
                .reshape([batch, self.bands, frames, dim]);
            trace(&format!("time_{i}"), y.clone());

            let y = y.swap_dims(1, 2).reshape([batch * frames, self.bands, dim]);
            x = freq
                .forward(y, &freq_rotary)
                .reshape([batch, frames, self.bands, dim]);
            trace(&format!("freq_{i}"), x.clone());
        }

        let x = self.final_norm.forward(x);
        trace("final_norm", x.clone());

        let masks = self
            .mask_estimators
            .iter()
            .map(|estimator| estimator.forward(&x))
            .collect();
        let masks: Tensor<4> = Tensor::stack(masks, 1);
        let stems = self.mask_estimators.len();
        masks
            .reshape([batch, stems, frames, freqs, 2])
            .swap_dims(2, 3)
    }
}

mod chunks;
mod config;
mod contract;
mod layers;
mod loader;
mod model;
mod plain;
mod separate;
mod stft;

#[cfg(feature = "audio-htdemucs")]
pub mod htdemucs;

pub use burn::prelude::Device;
pub use chunks::{Chunking, overlap_add};
pub use config::{Config, ConfigError};
pub use contract::{SeparateError, SeparationModel};
pub use loader::{Architecture, LoadError, load};
pub use model::{BsRoformer, Precision, convert_to_half};
pub use realfft::num_complex::Complex32;
pub use stft::Stft;

pub use crate::audio::weights::{Weights, WeightsError};
pub use crate::audio::{Cancelled, ModelFile};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct StereoBuffer {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

impl StereoBuffer {
    pub fn new(sample_rate: u32, samples: Vec<f32>) -> Self {
        debug_assert!(
            samples.len().is_multiple_of(2),
            "stereo buffer needs an even sample count"
        );
        Self {
            sample_rate,
            samples,
        }
    }

    pub fn frames(&self) -> usize {
        self.samples.len() / 2
    }

    pub fn duration_secs(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sample_rate)
    }
}

mod config;
mod encoder;
mod front_end;
mod gguf;
mod layers;
mod loader;
mod model;
mod transducer;
mod vocabulary;
mod windows;
mod words;

pub use burn::prelude::Device;
pub use config::{Config, ConfigError};
pub use encoder::Encoder;
pub use front_end::{FrontEnd, HOP, SAMPLE_RATE};
pub use gguf::ParakeetGguf;
pub use loader::LoadError;
pub use model::{Options, Parakeet, TranscribeError};
pub use transducer::{Emission, Transducer};
pub use vocabulary::{Vocabulary, VocabularyError};
pub use words::{Transcript, Word};

pub use crate::audio::weights::{Weights, WeightsError};
pub use crate::audio::{Cancelled, ModelFile};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MonoBuffer {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

impl MonoBuffer {
    #[must_use]
    pub fn new(sample_rate: u32, samples: Vec<f32>) -> Self {
        Self {
            sample_rate,
            samples,
        }
    }

    #[must_use]
    pub fn duration_secs(&self) -> f64 {
        self.samples.len() as f64 / f64::from(self.sample_rate)
    }
}

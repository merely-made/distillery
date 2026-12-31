use burn::prelude::*;
use burn::tensor::{DType, TensorData};

use super::config::Config;
use super::encoder::Encoder;
use super::front_end::{FrontEnd, HOP, SAMPLE_RATE};
use super::loader::LoadError;
use super::transducer::{Emission, Transducer};
use super::vocabulary::Vocabulary;
use super::windows::quiet_windows;
use super::words::Transcript;
use super::{MonoBuffer, Weights};
use crate::audio::Cancelled;
use crate::audio::weights::Source;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub window_seconds: f64,
    pub max_symbols_per_frame: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            window_seconds: 60.0,
            max_symbols_per_frame: 10,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum TranscribeError {
    #[error("sample rate mismatch: the model runs at {expected} Hz, the buffer says {got} Hz")]
    SampleRate { expected: u32, got: u32 },
    #[error("a window of {0} seconds is not at least {MIN_WINDOW_SECONDS}")]
    Window(f64),
    #[error("max_symbols_per_frame is 0")]
    MaxSymbols,
    #[error("transcription cancelled")]
    Cancelled,
}

const MIN_WINDOW_SECONDS: f64 = 1.0;

impl From<Cancelled> for TranscribeError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

pub struct Parakeet {
    config: Config,
    vocabulary: Vocabulary,
    front_end: FrontEnd,
    encoder: Encoder,
    transducer: Transducer,
    device: Device,
}

impl Parakeet {
    pub fn load(
        weights: &Weights,
        config: Config,
        vocabulary: Vocabulary,
        device: &Device,
    ) -> Result<Self, LoadError> {
        if ![config.blank(), config.vocab].contains(&vocabulary.len()) {
            return Err(LoadError::Vocabulary {
                pieces: vocabulary.len(),
                tokens: config.blank(),
            });
        }
        let source = Source {
            weights,
            device,
            dtype: DType::F32,
        };
        Ok(Self {
            front_end: FrontEnd::new(config.mel_bins),
            encoder: Encoder::load(&source, &config)?,
            transducer: Transducer::load(&source, &config)?,
            device: device.clone(),
            config,
            vocabulary,
        })
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }

    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    #[must_use]
    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    fn frame_samples(&self) -> usize {
        HOP * self.config.subsampling_factor()
    }

    pub fn transcribe(
        &self,
        input: &MonoBuffer,
        options: &Options,
        progress: &dyn Fn(f32),
        cancel: &dyn Fn() -> bool,
    ) -> Result<Transcript, TranscribeError> {
        let emissions = self.emissions(input, options, progress, cancel)?;
        Ok(self.transcript(&emissions, input.duration_secs()))
    }

    #[must_use]
    pub fn transcript(&self, emissions: &[Emission], duration_secs: f64) -> Transcript {
        let frame_seconds = self.frame_samples() as f64 / f64::from(SAMPLE_RATE);
        Transcript::new(emissions, &self.vocabulary, frame_seconds, duration_secs)
    }

    pub fn emissions(
        &self,
        input: &MonoBuffer,
        options: &Options,
        progress: &dyn Fn(f32),
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<Emission>, TranscribeError> {
        if input.sample_rate != SAMPLE_RATE {
            return Err(TranscribeError::SampleRate {
                expected: SAMPLE_RATE,
                got: input.sample_rate,
            });
        }
        if options.window_seconds.is_nan() || options.window_seconds < MIN_WINDOW_SECONDS {
            return Err(TranscribeError::Window(options.window_seconds));
        }
        if options.max_symbols_per_frame == 0 {
            return Err(TranscribeError::MaxSymbols);
        }
        let longest = (options.window_seconds * f64::from(SAMPLE_RATE)) as usize;
        let step = self.frame_samples();
        let mut emissions = Vec::new();
        for window in quiet_windows(&input.samples, longest, step) {
            if cancel() {
                return Err(TranscribeError::Cancelled);
            }
            let first = window.start / step;
            let done = window.end as f32 / input.samples.len() as f32;
            let features = self.front_end.features(&input.samples[window]);
            if let Some(encoded) = self.encode(features, &mut |_, _| {}) {
                let found =
                    self.transducer
                        .decode(encoded, options.max_symbols_per_frame, cancel)?;
                emissions.extend(found.into_iter().map(|emission| Emission {
                    frame: first + emission.frame,
                    ..emission
                }));
            }
            progress(done);
        }
        if input.samples.is_empty() {
            progress(1.0);
        }
        Ok(emissions)
    }

    #[must_use]
    pub fn front_end(&self) -> &FrontEnd {
        &self.front_end
    }

    pub fn encode(
        &self,
        features: Vec<f32>,
        trace: &mut dyn FnMut(&str, &Tensor<3>),
    ) -> Option<Tensor<2>> {
        let mels = self.front_end.mels();
        let frames = features.len() / mels;
        (frames > 0).then(|| {
            let features =
                Tensor::<3>::from_data(TensorData::new(features, [1, frames, mels]), &self.device);
            self.encoder
                .forward_traced(features, trace)
                .squeeze_dim::<2>(0)
        })
    }
}

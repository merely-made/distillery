use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use super::{Complex32, StereoBuffer, overlap_add};

use super::contract::SeparationModel;
use super::model::BsRoformer;
use crate::audio::Cancelled;

const CHANNELS: usize = 2;

impl BsRoformer {
    pub fn separate(
        &self,
        input: &StereoBuffer,
        progress: &dyn Fn(f32),
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<StereoBuffer>, Cancelled> {
        let stems = self.mask_estimators.len();
        overlap_add(input, stems, self.chunking, |chunk, done| {
            if cancel() {
                return Err(Cancelled);
            }
            let stems = self.separate_chunk(chunk);
            progress(done);
            Ok(stems)
        })
    }

    pub fn separate_chunk(&self, chunk: &[f32]) -> Vec<Vec<f32>> {
        let length = chunk.len() / CHANNELS;
        let spectra = std::thread::scope(|scope| {
            [0, 1]
                .map(|channel| {
                    scope.spawn(move || {
                        let signal: Vec<f32> = chunk
                            .iter()
                            .skip(channel)
                            .step_by(CHANNELS)
                            .copied()
                            .collect();
                        self.stft.forward(&signal)
                    })
                })
                .map(|thread| thread.join().expect("STFT thread panicked"))
        });

        let freqs = self.stft.freqs();
        let frames = self.stft.frames(length);
        let input = TensorData::new(
            model_input(&spectra, freqs, frames),
            [1, freqs * CHANNELS, frames, 2],
        );
        let masks = self
            .forward(Tensor::from_data(input, &self.device))
            .cast(DType::F32);

        std::thread::scope(|scope| {
            let threads: Vec<_> = (0..self.mask_estimators.len())
                .map(|stem| {
                    let masks: Vec<f32> = masks
                        .clone()
                        .narrow(1, stem, 1)
                        .into_data()
                        .try_to_vec()
                        .expect("cast to f32");
                    let spectra = &spectra;
                    scope.spawn(move || {
                        let channels = [0, 1].map(|channel| {
                            let masked =
                                apply_mask(&spectra[channel], &masks, channel, freqs, frames);
                            self.stft.inverse(&masked, length)
                        });
                        channels[0]
                            .iter()
                            .zip(&channels[1])
                            .flat_map(|(left, right)| [*left, *right])
                            .collect()
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().expect("inverse STFT thread panicked"))
                .collect()
        })
    }
}

fn model_input(spectra: &[Vec<Complex32>; CHANNELS], freqs: usize, frames: usize) -> Vec<f32> {
    let mut input = Vec::with_capacity(freqs * CHANNELS * frames * 2);
    for freq in 0..freqs {
        for spectrum in spectra {
            for frame in 0..frames {
                let bin = spectrum[frame * freqs + freq];
                input.extend([bin.re, bin.im]);
            }
        }
    }
    input
}

fn apply_mask(
    spectrum: &[Complex32],
    masks: &[f32],
    channel: usize,
    freqs: usize,
    frames: usize,
) -> Vec<Complex32> {
    let mut masked = vec![Complex32::ZERO; spectrum.len()];
    for freq in 1..freqs {
        let row = &masks[(freq * CHANNELS + channel) * frames * 2..][..frames * 2];
        for (frame, mask) in row.as_chunks::<2>().0.iter().enumerate() {
            let index = frame * freqs + freq;
            masked[index] = spectrum[index] * Complex32::new(mask[0], mask[1]);
        }
    }
    masked
}

impl SeparationModel for BsRoformer {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn stem_names(&self) -> &[String] {
        &self.stem_names
    }

    fn separate_at_model_rate(
        &self,
        input: &StereoBuffer,
        progress: &dyn Fn(f32),
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<StereoBuffer>, Cancelled> {
        BsRoformer::separate(self, input, progress, cancel)
    }
}

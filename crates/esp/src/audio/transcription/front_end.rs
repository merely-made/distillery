use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

pub const SAMPLE_RATE: u32 = 16_000;
pub const HOP: usize = 160;

const N_FFT: usize = 512;
const WINDOW: usize = 400;
const PREEMPHASIS: f32 = 0.97;
const LOG_GUARD: f64 = 1.0 / (1 << 24) as f64;
const NORM_EPSILON: f64 = 1e-5;

pub struct FrontEnd {
    mels: usize,
    window: Vec<f64>,
    filters: Vec<f32>,
    fft: Arc<dyn RealToComplex<f64>>,
}

impl FrontEnd {
    #[must_use]
    pub fn new(mels: usize) -> Self {
        let window = (0..WINDOW)
            .map(|i| {
                let phase = std::f64::consts::TAU * i as f64 / (WINDOW - 1) as f64;
                0.5 - 0.5 * phase.cos()
            })
            .collect();
        Self {
            mels,
            window,
            filters: slaney_filters(mels),
            fft: RealFftPlanner::new().plan_fft_forward(N_FFT),
        }
    }

    #[must_use]
    pub fn mels(&self) -> usize {
        self.mels
    }

    #[must_use]
    pub fn filters(&self) -> &[f32] {
        &self.filters
    }

    #[must_use]
    pub fn frames(&self, samples: usize) -> usize {
        samples / HOP
    }

    #[must_use]
    pub fn features(&self, samples: &[f32]) -> Vec<f32> {
        normalize(&self.log_mels(samples), self.mels)
    }

    fn log_mels(&self, samples: &[f32]) -> Vec<f64> {
        let frames = self.frames(samples.len());
        let bins = N_FFT / 2 + 1;
        let mut emphasized = vec![0.0; samples.len() + WINDOW];
        let centered = &mut emphasized[WINDOW / 2..][..samples.len()];
        let mut last = 0.0;
        for (out, sample) in centered.iter_mut().zip(samples) {
            *out = sample - PREEMPHASIS * last;
            last = *sample;
        }

        let mut input = self.fft.make_input_vec();
        let mut spectrum = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = vec![0.0f64; bins];
        let mut out = Vec::with_capacity(frames * self.mels);
        for frame in 0..frames {
            let segment = &emphasized[frame * HOP..][..WINDOW];
            input[WINDOW..].fill(0.0);
            for ((x, sample), weight) in input.iter_mut().zip(segment).zip(&self.window) {
                *x = f64::from(*sample) * weight;
            }
            self.fft
                .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                .expect("buffers come from the plan");
            for (power, bin) in power.iter_mut().zip(&spectrum) {
                *power = bin.norm_sqr();
            }
            out.extend(self.filters.chunks_exact(bins).map(|filter| {
                let energy: f64 = filter
                    .iter()
                    .zip(&power)
                    .map(|(a, b)| f64::from(*a) * b)
                    .sum();
                (energy + LOG_GUARD).ln()
            }));
        }
        out
    }
}

fn normalize(log_mels: &[f64], mels: usize) -> Vec<f32> {
    let frames = log_mels.len() / mels;
    let mut features = vec![0.0; log_mels.len()];
    for mel in 0..mels {
        let values = || log_mels.iter().skip(mel).step_by(mels);
        let mean = values().sum::<f64>() / frames.max(1) as f64;
        let squares: f64 = values().map(|v| (v - mean).powi(2)).sum();
        let deviation = (squares / frames.saturating_sub(1).max(1) as f64).sqrt() + NORM_EPSILON;
        for (feature, value) in features.iter_mut().skip(mel).step_by(mels).zip(values()) {
            *feature = ((value - mean) / deviation) as f32;
        }
    }
    features
}

fn slaney_filters(mels: usize) -> Vec<f32> {
    const LINEAR_STEP: f64 = 200.0 / 3.0;
    const LOG_START: f64 = 1000.0;
    let log_step = 6.4f64.ln() / 27.0;
    let to_mel = |hz: f64| {
        if hz >= LOG_START {
            LOG_START / LINEAR_STEP + (hz / LOG_START).ln() / log_step
        } else {
            hz / LINEAR_STEP
        }
    };
    let to_hz = |mel: f64| {
        let start = LOG_START / LINEAR_STEP;
        if mel >= start {
            LOG_START * ((mel - start) * log_step).exp()
        } else {
            mel * LINEAR_STEP
        }
    };
    let nyquist = f64::from(SAMPLE_RATE) / 2.0;
    let top = to_mel(nyquist);
    let edges: Vec<f64> = (0..mels + 2)
        .map(|i| to_hz(top * i as f64 / (mels + 1) as f64))
        .collect();
    let bins = N_FFT / 2 + 1;
    let mut filters = Vec::with_capacity(mels * bins);
    for edge in edges.windows(3) {
        let [low, center, high] = [edge[0], edge[1], edge[2]];
        let scale = 2.0 / (high - low);
        for bin in 0..bins {
            let hz = nyquist * bin as f64 / (bins - 1) as f64;
            let rising = (hz - low) / (center - low);
            let falling = (high - hz) / (high - center);
            filters.push((rising.min(falling).max(0.0) * scale) as f32);
        }
    }
    filters
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_is_loudest_in_the_mel_that_holds_it() {
        let front_end = FrontEnd::new(128);
        let tone: Vec<f32> = (0..16_000)
            .map(|i| (std::f32::consts::TAU * 1000.0 * i as f32 / 16_000.0).sin())
            .collect();
        let mels = front_end.log_mels(&tone);
        assert_eq!(mels.len(), 100 * 128);
        let frame = &mels[50 * 128..][..128];
        let loudest = (0..128)
            .max_by(|a, b| frame[*a].total_cmp(&frame[*b]))
            .expect("mels");
        let filter = &front_end.filters()[loudest * 257..][..257];
        assert!(filter[32] > 0.0, "mel {loudest} does not hold 1 kHz");
    }

    #[test]
    fn features_have_no_mean_and_unit_deviation() {
        let front_end = FrontEnd::new(80);
        let mut state = 1u32;
        let noise: Vec<f32> = (0..32_000)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (f64::from(state) / f64::from(1u32 << 31) - 1.0) as f32
            })
            .collect();
        let features = front_end.features(&noise);
        for mel in 0..80 {
            let values: Vec<f64> = features[mel..]
                .iter()
                .step_by(80)
                .map(|v| f64::from(*v))
                .collect();
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let variance =
                values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64;
            assert!(mean.abs() < 1e-5 && (variance - 1.0).abs() < 1e-3, "{mel}");
        }
    }

    #[test]
    fn silence_and_short_buffers_stay_finite() {
        let front_end = FrontEnd::new(128);
        assert!(front_end.features(&[0.0; 159]).is_empty());
        for samples in [160, 320, 16_000] {
            let features = front_end.features(&vec![0.0; samples]);
            assert_eq!(features.len(), samples / HOP * 128);
            assert!(features.iter().all(|v| v.is_finite()));
        }
    }
}

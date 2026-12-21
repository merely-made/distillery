#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn from_entropy() -> (Self, u64) {
        use std::hash::{BuildHasher, Hasher};
        let seed = std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish();
        (Self::new(seed), seed)
    }

    pub(crate) fn stream(seed: u64, label: u64, position: u64) -> Self {
        let first = Self::new(seed ^ label).next_u64();
        Self::new(Self::new(first ^ position).next_u64())
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Debug, Clone)]
pub struct Sampler {
    temperature: f32,
    top_p: Option<f32>,
    seed: u64,
    rng: SplitMix64,
}

impl Sampler {
    pub fn skip_draws(&mut self, draws: u64) {
        self.rng.0 = self
            .rng
            .0
            .wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(draws));
    }

    pub fn new(temperature: f32, top_p: Option<f32>, seed: u64) -> Self {
        debug_assert!(temperature > 0.0);
        Self {
            temperature,
            top_p,
            seed,
            rng: SplitMix64::new(seed),
        }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn position(&mut self, draws: u64) {
        self.rng = SplitMix64::new(self.seed);
        self.skip_draws(draws);
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let weighted = self.kept(logits);
        let total: f32 = weighted.iter().map(|(_, w)| w).sum();
        let mut u = self.rng.next_f64() as f32 * total;
        for (id, w) in &weighted {
            u -= w;
            if u <= 0.0 {
                return *id;
            }
        }
        weighted.last().map(|(id, _)| *id).unwrap_or(0)
    }

    pub fn probabilities(&self, logits: &[f32]) -> Vec<f32> {
        let weighted = self.kept(logits);
        let total: f32 = weighted.iter().map(|(_, w)| w).sum();
        let mut out = vec![0f32; logits.len()];
        for (id, w) in weighted {
            out[id as usize] = w / total;
        }
        out
    }

    fn kept(&self, logits: &[f32]) -> Vec<(u32, f32)> {
        let inv_t = 1.0 / self.temperature;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weighted: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as u32, ((l - max) * inv_t).exp()))
            .collect();

        weighted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        if let Some(top_p) = self.top_p {
            let total: f32 = weighted.iter().map(|(_, w)| w).sum();
            let target = total * top_p.clamp(0.0, 1.0);
            let mut mass = 0.0;
            let mut keep = 0;
            for (i, (_, w)) in weighted.iter().enumerate() {
                mass += w;
                keep = i + 1;
                if mass >= target {
                    break;
                }
            }
            weighted.truncate(keep.max(1));
        }
        weighted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits() -> Vec<f32> {
        vec![2.0, -1.0, 2.5, -3.0]
    }

    #[test]
    fn same_seed_same_stream() {
        let mut a = Sampler::new(0.8, Some(0.9), 42);
        let mut b = Sampler::new(0.8, Some(0.9), 42);
        let sa: Vec<u32> = (0..32).map(|_| a.sample(&logits())).collect();
        let sb: Vec<u32> = (0..32).map(|_| b.sample(&logits())).collect();
        assert_eq!(sa, sb);
    }

    #[test]
    fn tiny_top_p_collapses_to_greedy() {
        let mut s = Sampler::new(1.0, Some(1.0e-6), 7);
        for _ in 0..16 {
            assert_eq!(s.sample(&logits()), 2, "nucleus of one = argmax");
        }
    }

    #[test]
    fn low_temperature_is_effectively_greedy() {
        let mut s = Sampler::new(0.01, None, 7);
        for _ in 0..16 {
            assert_eq!(s.sample(&logits()), 2);
        }
    }

    #[test]
    fn frequencies_track_the_distribution() {
        let mut s = Sampler::new(1.0, None, 1234);
        let mut counts = [0usize; 4];
        for _ in 0..2000 {
            counts[s.sample(&logits()) as usize] += 1;
        }
        assert!(counts[2] > counts[0], "counts: {counts:?}");
        assert!(counts[0] > counts[1], "counts: {counts:?}");
        assert!(counts[1] >= counts[3], "counts: {counts:?}");
        assert!(counts[2] + counts[0] > 1800, "counts: {counts:?}");
    }

    #[test]
    fn entropy_seeds_vary_across_draws() {
        let (_, s1) = SplitMix64::from_entropy();
        let (_, s2) = SplitMix64::from_entropy();
        assert_ne!(s1, s2);
    }
}

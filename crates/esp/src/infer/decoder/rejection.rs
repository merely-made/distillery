pub fn check(p: &[f32], q: &[f32], draft: u32, accept: f64, resample: f64) -> (u32, bool) {
    let at = draft as usize;
    let (pd, qd) = (f64::from(p[at]), f64::from(q[at]));
    if qd > 0.0 && accept < (pd / qd).min(1.0) {
        return (draft, true);
    }
    let residual: Vec<f32> = p.iter().zip(q).map(|(a, b)| (a - b).max(0.0)).collect();
    let weights = if residual.iter().any(|&w| w > 0.0) { &residual[..] } else { p };
    (draw(weights, resample), false)
}

pub fn draw(weights: &[f32], u: f64) -> u32 {
    let total: f64 = weights.iter().map(|&w| f64::from(w)).sum();
    let mut left = u * total;
    let mut last = 0;
    for (id, &w) in weights.iter().enumerate() {
        if w <= 0.0 {
            continue;
        }
        last = id;
        left -= f64::from(w);
        if left < 0.0 {
            return id as u32;
        }
    }
    last as u32
}

#[cfg(test)]
mod tests {
    use super::super::sample::SplitMix64;
    use super::*;

    fn histogram(p: &[f32], q: &[f32], trials: usize, seed: u64) -> Vec<f64> {
        let mut rng = SplitMix64::new(seed);
        let mut counts = vec![0usize; p.len()];
        for _ in 0..trials {
            let draft = draw(q, rng.next_f64());
            let (token, _) = check(p, q, draft, rng.next_f64(), rng.next_f64());
            counts[token as usize] += 1;
        }
        counts.iter().map(|&c| c as f64 / trials as f64).collect()
    }

    #[test]
    fn the_committed_token_is_distributed_as_the_main_model() {
        let p = [0.5, 0.3, 0.15, 0.05, 0.0];
        for q in [
            [0.2, 0.2, 0.2, 0.2, 0.2],
            [0.05, 0.05, 0.1, 0.4, 0.4],
            [0.5, 0.3, 0.15, 0.05, 0.0],
            [0.9, 0.1, 0.0, 0.0, 0.0],
        ] {
            let seen = histogram(&p, &q, 200_000, 7);
            for (id, (&want, got)) in p.iter().zip(&seen).enumerate() {
                assert!((f64::from(want) - got).abs() < 0.006, "q {q:?}: id {id} wants {want}, saw {got}");
            }
        }
    }

    #[test]
    fn a_drafter_equal_to_the_main_model_is_always_kept() {
        let p = [0.1, 0.6, 0.3];
        let mut rng = SplitMix64::new(3);
        for _ in 0..10_000 {
            let draft = draw(&p, rng.next_f64());
            assert_eq!(check(&p, &p, draft, rng.next_f64(), rng.next_f64()), (draft, true));
        }
    }

    #[test]
    fn a_refused_draft_is_replaced_from_the_residual() {
        let p = [0.0, 0.5, 0.5];
        let q = [0.5, 0.5, 0.0];
        assert_eq!(check(&p, &q, 0, 0.0, 0.3), (2, false));
        assert_eq!(check(&p, &q, 1, 0.99, 0.3), (1, true));
    }
}

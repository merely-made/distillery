use std::ops::Range;

pub(super) fn quiet_windows(samples: &[f32], longest: usize, step: usize) -> Vec<Range<usize>> {
    let longest = (longest / step).max(1) * step;
    let search = (longest / step / 6).max(1);
    let energy = |at: usize| -> f32 { samples[at..at + step].iter().map(|x| x * x).sum() };
    let mut windows = Vec::new();
    let mut start = 0;
    while samples.len() - start > longest {
        let end = start + longest;
        let cut = (1..=search)
            .map(|back| end - back * step)
            .min_by(|a, b| energy(*a).total_cmp(&energy(*b)))
            .map_or(end, |quietest| quietest + step);
        windows.push(start..cut);
        start = cut;
    }
    if start < samples.len() {
        windows.push(start..samples.len());
    }
    windows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_tile_the_buffer_and_cut_in_the_quiet() {
        let mut samples = vec![1.0; 1000];
        samples[540..550].fill(0.0);
        let windows = quiet_windows(&samples, 600, 10);
        assert_eq!(windows, [0..550, 550..1000]);
        let whole = quiet_windows(&samples[..300], 600, 10);
        assert_eq!((whole.len(), whole[0].clone()), (1, 0..300));
        assert!(quiet_windows(&[], 600, 10).is_empty());

        let windows = quiet_windows(&samples, 35, 10);
        assert_eq!(windows.first().map(|w| w.start), Some(0));
        assert_eq!(windows.last().map(|w| w.end), Some(1000));
        for pair in windows.windows(2) {
            assert_eq!(pair[0].end, pair[1].start);
            assert!(pair[0].len() <= 30 && pair[0].start.is_multiple_of(10));
        }
    }
}

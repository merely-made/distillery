fn axis(size: usize, side: usize) -> Vec<([usize; 2], [f32; 2])> {
    (0..size)
        .map(|index| {
            let source = (index as f32 + 0.5) * side as f32 / size as f32 - 0.5;
            let floor = source.floor();
            let taps = [0, 1].map(|offset| ((floor as i64 + offset).clamp(0, side as i64 - 1)) as usize);
            let weights = [0.0f32, 1.0].map(|offset| (1.0 - (source - floor - offset).abs()).max(0.0));
            (taps, weights)
        })
        .collect()
}

pub(super) fn patch_cells(rows: usize, columns: usize, merge: usize) -> Vec<(usize, usize)> {
    let mut cells = Vec::with_capacity(rows * columns * merge * merge);
    for block_row in 0..rows {
        for block_column in 0..columns {
            for row in 0..merge {
                for column in 0..merge {
                    cells.push((block_row * merge + row, block_column * merge + column));
                }
            }
        }
    }
    cells
}

pub(super) fn sampled(
    table: &[f32],
    side: usize,
    width: usize,
    patch_rows: usize,
    patch_columns: usize,
    cells: &[(usize, usize)],
) -> Vec<f32> {
    let (down, across) = (axis(patch_rows, side), axis(patch_columns, side));
    let mut out = Vec::with_capacity(cells.len() * width);
    for &(row, column) in cells {
        let ((row_taps, row_weights), (column_taps, column_weights)) = (&down[row], &across[column]);
        let taps: [(usize, f32); 4] = std::array::from_fn(|tap| {
            let (r, c) = (tap / 2, tap % 2);
            (row_taps[r] * side + column_taps[c], row_weights[r] * column_weights[c])
        });
        for channel in 0..width {
            let mut sum = 0.0f32;
            for (index, weight) in taps {
                sum += table[index * width + channel] * weight;
            }
            out.push(sum);
        }
    }
    out
}

pub(super) fn rotary(cells: &[(usize, usize)], head_dim: usize, base: f64) -> (Vec<f32>, Vec<f32>) {
    let spatial = head_dim / 2;
    let inverse: Vec<f32> = (0..spatial)
        .step_by(2)
        .map(|k| 1.0 / (base as f32).powf(k as f32 / spatial as f32))
        .collect();
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    for (row, column) in std::iter::once((0, 0)).chain(cells.iter().map(|&(r, c)| (r + 1, c + 1))) {
        for position in [column, row] {
            for frequency in &inverse {
                let angle = position as f32 * frequency;
                cos.extend([angle.cos(); 2]);
                sin.extend([angle.sin(); 2]);
            }
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_grid_the_size_of_the_table_samples_it_exactly() {
        let table: Vec<f32> = (0..8).map(|v| v as f32).collect();
        let cells = [(0, 0), (0, 1), (1, 0), (1, 1)];
        assert_eq!(sampled(&table, 2, 2, 2, 2, &cells), table);
    }

    #[test]
    fn a_larger_grid_clamps_at_the_border_and_blends_between() {
        let table = [0.0, 10.0, 20.0, 30.0];
        let cells: Vec<_> = (0..4).map(|c| (0, c)).collect();
        let out = sampled(&table, 2, 1, 1, 4, &cells);
        let want = [10.0, 12.5, 17.5, 20.0];
        for (got, want) in out.iter().zip(want) {
            assert!((got - want).abs() < 1e-5, "{out:?}");
        }
    }

    #[test]
    fn rotary_starts_at_zero_for_the_class_token_and_pairs_channels() {
        let (cos, sin) = rotary(&[(0, 0)], 8, 10000.0);
        assert_eq!(&cos[..8], &[1.0; 8]);
        assert_eq!(&sin[..8], &[0.0; 8]);
        assert_eq!(&cos[8..12], &cos[12..16]);
        assert_eq!(cos[8], cos[9]);
        assert!((cos[8] - 1.0f32.cos()).abs() < 1e-6);
    }
}

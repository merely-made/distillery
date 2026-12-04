// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The small operations the layers are made of, on one row of tokens
//! (`[tokens, width]`, no batch dimension).

use burn::tensor::{Tensor, activation::softmax};

/// The epsilon of the norms that read saved layer inputs, which the
/// reference fixes rather than taking from the config.
pub(super) const STATE_NORM_EPSILON: f64 = 1e-6;

/// Divide by the root mean square over the last dimension.
pub(super) fn rms<const D: usize>(x: Tensor<D>, epsilon: f64) -> Tensor<D> {
    let scale = x.clone().square().mean_dim(D - 1).add_scalar(epsilon).sqrt().recip();
    x * scale
}

/// [`rms`], then a learned scale per channel.
pub(super) fn norm(x: Tensor<2>, weight: &Tensor<1>, epsilon: f64) -> Tensor<2> {
    rms(x, epsilon) * weight.clone().unsqueeze::<2>()
}

/// Shorten a vector over the last dimension to `threshold` when it is longer.
pub(super) fn l2_clip<const D: usize>(x: Tensor<D>, threshold: f64) -> Tensor<D> {
    let length = x.clone().square().sum_dim(D - 1).sqrt();
    let scale = length.add_scalar(1e-6).recip().mul_scalar(threshold).clamp_max(1.0);
    x * scale
}

/// `cap * tanh(x / cap)`.
pub(super) fn softcap<const D: usize>(x: Tensor<D>, cap: f64) -> Tensor<D> {
    x.div_scalar(cap).tanh().mul_scalar(cap)
}

/// Each query's mixture of `states` (`[tokens, width]` each): the states are
/// normalized, scored against the query, and summed by the softmax of the
/// scores. Returns `[tokens, queries, width]`.
pub(super) fn mix(states: &[Tensor<2>], queries: &Tensor<2>) -> Tensor<3> {
    let [tokens, width] = states[0].dims();
    let count = states.len();
    let stacked = Tensor::cat(
        states.iter().map(|state| state.clone().reshape([tokens, 1, width])).collect(),
        1,
    );
    let stacked = rms(stacked, STATE_NORM_EPSILON);
    let [queries_count, _] = queries.dims();
    let scores = stacked
        .clone()
        .reshape([tokens * count, width])
        .matmul(queries.clone().swap_dims(0, 1))
        .mul_scalar((width as f64).powf(-0.5))
        .reshape([tokens, count, queries_count]);
    softmax(scores, 1).swap_dims(1, 2).matmul(stacked)
}

/// Query `index` of [`mix`]'s result, as `[tokens, width]`.
pub(super) fn pick(mixed: &Tensor<3>, index: usize) -> Tensor<2> {
    let [tokens, _, width] = mixed.dims();
    mixed.clone().slice([0..tokens, index..index + 1, 0..width]).reshape([tokens, width])
}

/// The `taps - 1` inputs before `x` and `x` itself. `tail` keeps the newest
/// `taps - 1 + spare` inputs (zeros before the first), the spare ones for a
/// rewind.
fn context(x: &Tensor<2>, taps: usize, tail: &mut Option<Tensor<2>>, spare: usize) -> Tensor<2> {
    let [tokens, channels] = x.dims();
    let before = tail.take().unwrap_or_else(|| Tensor::zeros([taps - 1, channels], &x.device()));
    let all = Tensor::cat(vec![before, x.clone()], 0);
    let [held, _] = all.dims();
    *tail = Some(all.clone().slice([held - (taps - 1 + spare).min(held)..held, 0..channels]));
    all.slice([held - (taps - 1 + tokens)..held, 0..channels])
}

/// The causal convolution over each channel's own past, plus the input, over
/// `sqrt(taps + 1)`. `taps` is `[taps, channels]`, the last row weighting the
/// current token. `tail` holds the inputs before `x`, as [`context`] keeps them.
pub(super) fn conv(x: Tensor<2>, taps: &Tensor<2>, tail: &mut Option<Tensor<2>>, spare: usize) -> Tensor<2> {
    let [tokens, channels] = x.dims();
    let [count, _] = taps.dims();
    let context = context(&x, count, tail, spare);
    let mut out = x;
    for tap in 0..count {
        out = out
            + context.clone().slice([tap..tap + tokens, 0..channels])
                * taps.clone().slice([tap..tap + 1, 0..channels]);
    }
    out.div_scalar(((count + 1) as f64).sqrt())
}

/// [`conv`] with taps that also depend on the token: `fixed` is
/// `[taps, channels]` and `varying` `[tokens, heads, taps]`, one value for
/// every channel of a head, both indexed by how far back the tap reaches (row
/// 0 is the current token). The sum is over `sqrt(2 * taps + 1)`.
pub(super) fn varying_conv(
    x: Tensor<2>,
    fixed: &Tensor<2>,
    varying: Tensor<3>,
    tail: &mut Option<Tensor<2>>,
    spare: usize,
) -> Tensor<2> {
    let [tokens, channels] = x.dims();
    let [_, heads, count] = varying.dims();
    let context = context(&x, count, tail, spare);
    let mut out = x;
    for back in 0..count {
        let taps = varying
            .clone()
            .slice([0..tokens, 0..heads, back..back + 1])
            .expand([tokens, heads, channels / heads])
            .reshape([tokens, channels])
            + fixed.clone().slice([back..back + 1, 0..channels]);
        let first = count - 1 - back;
        out = out + context.clone().slice([first..first + tokens, 0..channels]) * taps;
    }
    out.div_scalar(((2 * count + 1) as f64).sqrt())
}

/// `x` without its last `drop` rows along `axis`; `None` when nothing is left.
/// `Err` when it holds fewer than `drop`.
pub(super) fn cut<const D: usize>(x: &mut Option<Tensor<D>>, axis: usize, drop: usize) -> Result<(), ()> {
    let Some(held) = x.take() else {
        return if drop == 0 { Ok(()) } else { Err(()) };
    };
    let rows = held.dims()[axis];
    if rows < drop {
        return Err(());
    }
    if rows > drop {
        let mut ranges = held.dims().map(|size| 0..size);
        ranges[axis] = 0..rows - drop;
        *x = Some(held.slice(ranges));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Device, TensorData};

    use super::*;

    fn tensor(values: &[f32], rows: usize) -> Tensor<2> {
        Tensor::from_data(TensorData::new(values.to_vec(), [rows, values.len() / rows]), &Device::flex())
    }

    fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn a_conv_fed_in_pieces_equals_one_fed_whole() {
        let x = tensor(&[1.0, -2.0, 0.5, 3.0, 2.0, 1.0, -1.0, 4.0, 0.25, 8.0], 5);
        // Row 2 weights the current token.
        let taps = tensor(&[0.5, 1.0, -1.0, 2.0, 3.0, 0.1], 3);
        let whole = values(conv(x.clone(), &taps, &mut None, 0));
        // Token 2, channel 0: 2*3 (now) + 0.5*-1 (one back) + 1*0.5 (two back) + 2 (itself).
        assert!((whole[4] - (6.0 - 0.5 + 0.5 + 2.0) / 2.0).abs() < 1e-6);
        let mut tail = None;
        let mut pieces = values(conv(x.clone().slice([0..1, 0..2]), &taps, &mut tail, 2));
        pieces.extend(values(conv(x.clone().slice([1..4, 0..2]), &taps, &mut tail, 2)));
        pieces.extend(values(conv(x.slice([4..5, 0..2]), &taps, &mut tail, 2)));
        for (a, b) in whole.iter().zip(&pieces) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn a_varying_conv_with_no_variation_is_the_fixed_one_reversed() {
        let x = tensor(&[1.0, -2.0, 0.5, 3.0, 2.0, 1.0, -1.0, 4.0], 4);
        let by_reach = tensor(&[3.0, 0.1, -1.0, 2.0, 0.5, 1.0], 3);
        let by_tap = tensor(&[0.5, 1.0, -1.0, 2.0, 3.0, 0.1], 3);
        let zeros = Tensor::zeros([4, 1, 3], &Device::flex());
        let varying = values(varying_conv(x.clone(), &by_reach, zeros, &mut None, 0));
        let fixed = values(conv(x, &by_tap, &mut None, 0));
        for (a, b) in varying.iter().zip(&fixed) {
            assert!((a * 7f32.sqrt() - b * 2.0).abs() < 1e-5);
        }
    }

    #[test]
    fn a_long_vector_is_clipped_and_a_short_one_kept() {
        let clipped = values(l2_clip(tensor(&[3.0, 4.0, 0.3, 0.4], 2), 1.0));
        assert!((clipped[0] - 0.6).abs() < 1e-5 && (clipped[1] - 0.8).abs() < 1e-5);
        assert_eq!(&clipped[2..], &[0.3, 0.4]);
    }

    #[test]
    fn one_state_mixes_to_itself_normalized() {
        let state = tensor(&[3.0, 4.0], 1);
        let mixed = values(mix(&[state], &tensor(&[0.7, -0.2], 1)));
        let rms = (12.5f32).sqrt();
        assert!((mixed[0] - 3.0 / rms).abs() < 1e-5 && (mixed[1] - 4.0 / rms).abs() < 1e-5);
    }
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The head's recurrent correction (`rnn_hidden`), as vLLM's
//! `Inkling2MarkovHead` and `Inkling2DSparkSpeculator._sample_sequential`
//! compute it (vLLM `nvidia/dspark.py`, `speculator.py`, `nvidia/ops/dspark.py`
//! `markov_gate`, commit `eca2dfec`, Apache-2.0), in f32 without its bf16
//! rounding.
//!
//! `rnn_proj` reads `[state, w1[previous], hidden, f_rnn]`; its output splits
//! into a gate, a candidate and an output. `hidden_out` is folded into the
//! output embedding once, in f64, so the latent becomes a bias on the logits.

use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Tensor, TensorData};

use super::draft_file::DraftFile;
use super::held::{Embedding, OrdinaryHold, Weight};
use super::names::TEXT;
use super::ops::softcap;
use super::{Checkpoint, bad_weights};
use crate::infer::InferError;

/// Output-embedding rows read and folded at a time.
const FOLD_ROWS: usize = 8_192;

pub(super) struct MarkovHead {
    rank: usize,
    /// `markov_w1`, `[padded vocab, rank]`, bf16 in host memory.
    table: Embedding,
    /// The columns of `rnn_proj` for `[state, w1[previous]]`: `[2 rank, 3 rank]`.
    recurrent: Weight,
    /// For the draft's hidden row: `[hidden, 3 rank]`.
    hidden: Weight,
    /// For `f_rnn`: `[hidden, 3 rank]`.
    context: Weight,
    bias: Tensor<1>,
    pub(super) dflare_norm: Tensor<1>,
    /// `unembed . hidden_out`, `[rank, vocab]`.
    fold: Weight,
    /// `unembed . hidden_out.bias`, `[vocab]`.
    fold_bias: Tensor<1>,
    /// Seconds the fold took at open, reads of the output embedding included.
    pub(super) fold_seconds: f64,
}

/// The index of the first largest score.
pub(super) fn argmax(row: &[f32]) -> u32 {
    let mut best = 0;
    for (index, score) in row.iter().enumerate() {
        if *score > row[best] {
            best = index;
        }
    }
    best as u32
}

/// The `[rows, columns]` matrix's columns `from..to`, row-major.
fn columns(values: &[f32], width: usize, from: usize, to: usize) -> Vec<f32> {
    values.chunks_exact(width).flat_map(|row| row[from..to].iter().copied()).collect()
}

/// `rows . weight` and `rows . bias` in f64 for row-major `rows` of `hidden`
/// columns, `weight` `[hidden, rank]` and `bias` `[hidden]`, rounded to f32.
fn fold_rows(rows: &[f32], hidden: usize, weight: &[f64], bias: &[f64], rank: usize) -> (Vec<f32>, Vec<f32>) {
    let count = rows.len() / hidden;
    let (mut folded, mut biases) = (vec![0f32; count * rank], vec![0f32; count]);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(count.max(1));
    let per = count.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        for ((rows, folded), biases) in
            rows.chunks(per * hidden).zip(folded.chunks_mut(per * rank)).zip(biases.chunks_mut(per))
        {
            scope.spawn(move || {
                let mut sum = vec![0f64; rank];
                for ((row, out), bias_out) in rows.chunks_exact(hidden).zip(folded.chunks_exact_mut(rank)).zip(biases) {
                    sum.fill(0.0);
                    let mut bias_sum = 0f64;
                    for (k, &u) in row.iter().enumerate() {
                        let u = f64::from(u);
                        bias_sum += u * bias[k];
                        for (s, w) in sum.iter_mut().zip(&weight[k * rank..(k + 1) * rank]) {
                            *s += u * w;
                        }
                    }
                    for (o, s) in out.iter_mut().zip(&sum) {
                        *o = *s as f32;
                    }
                    *bias_out = bias_sum as f32;
                }
            });
        }
    });
    (folded, biases)
}

impl MarkovHead {
    /// Read the head from `file` and fold `hidden_out` into the checkpoint's
    /// output embedding (its unpadded rows, the ones esp scores).
    pub(super) fn read(
        file: &mut DraftFile,
        checkpoint: &mut Checkpoint,
        rank: usize,
        hold: OrdinaryHold,
        device: &Device,
    ) -> Result<Self, InferError> {
        let text = checkpoint.config().text_config.clone();
        let (hidden, vocab) = (text.hidden_size, text.unpadded_vocab_size);
        let m = "markov_head.";
        let vector = |values: Vec<f32>| {
            let length = values.len();
            Tensor::<1>::from_data(TensorData::new(values, [length]), device)
        };

        let projection = file.f32(&format!("{m}rnn_proj.weight"))?;
        let width = 2 * rank + 2 * hidden;
        let part = |from: usize, to: usize| Weight::new(columns(&projection, width, from, to), 3 * rank, to - from, hold, device);
        let recurrent = part(0, 2 * rank)?;
        let hidden_part = part(2 * rank, 2 * rank + hidden)?;
        let context = part(2 * rank + hidden, width)?;

        let folding = std::time::Instant::now();
        let out: Vec<f64> = file.f32(&format!("{m}hidden_out.weight"))?.into_iter().map(f64::from).collect();
        let out_bias: Vec<f64> = file.f32(&format!("{m}hidden_out.bias"))?.into_iter().map(f64::from).collect();
        let (mut folded, mut fold_bias) = (Vec::with_capacity(vocab * rank), Vec::with_capacity(vocab));
        let unembed = format!("{TEXT}unembed.weight");
        for first in (0..vocab).step_by(FOLD_ROWS) {
            let rows = checkpoint.read_rows_f32(&unembed, first, FOLD_ROWS.min(vocab - first))?;
            let (weights, biases) = fold_rows(&rows, hidden, &out, &out_bias, rank);
            folded.extend(weights);
            fold_bias.extend(biases);
        }
        if folded.iter().chain(&fold_bias).any(|v| !v.is_finite()) {
            return Err(bad_weights("the folded Markov projection is not finite"));
        }

        Ok(Self {
            rank,
            table: Embedding { rows: file.bf16(&format!("{m}markov_w1.weight"))?, hidden: rank },
            recurrent,
            hidden: hidden_part,
            context,
            bias: vector(file.f32(&format!("{m}rnn_proj.bias"))?),
            dflare_norm: vector(file.f32(&format!("{m}dflare_norm.weight"))?),
            fold: Weight::new(folded, vocab, rank, hold, device)?,
            fold_bias: vector(fold_bias),
            fold_seconds: folding.elapsed().as_secs_f64(),
        })
    }

    /// Bytes the head holds: the table, the projections, the fold and its bias.
    pub(super) fn bytes(&self) -> usize {
        let weights = [&self.recurrent, &self.hidden, &self.context, &self.fold];
        self.table.rows.len() * 2 + weights.iter().map(|weight| weight.bytes()).sum::<usize>() + self.fold_bias.dims()[0] * 4
    }

    fn table_row(&self, token: u32, device: &Device) -> Result<Tensor<2>, InferError> {
        let row: Vec<f32> = self
            .table
            .row(i64::from(token))
            .ok_or_else(|| InferError::InvalidRequest(format!("inkling: token {token} is outside the vocabulary")))?
            .collect();
        Ok(Tensor::from_data(TensorData::new(row, [1, self.rank]), device))
    }

    /// Draft: one step per row of `hidden` (`[steps, hidden]`, the block's
    /// final-normed mask rows) against `base` (`[steps, vocab]`), the previous
    /// token starting as `anchor` and then each token `choose` picks from a
    /// step's final logits. Returns the tokens, the final logits and the state
    /// after each step.
    pub(super) fn run(
        &self,
        hidden: Tensor<2>,
        base: Tensor<2>,
        f_rnn: Tensor<2>,
        anchor: u32,
        cap: f64,
        choose: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Result<(Vec<u32>, Tensor<2>, Tensor<2>), InferError> {
        let device = hidden.device();
        let [steps, _] = hidden.dims();
        let [_, vocab] = base.dims();
        let r = self.rank;
        // The bias and the `[hidden, f_rnn]` columns, for every step at once.
        let fixed = hidden.matmul(self.hidden.get()) + f_rnn.matmul(self.context.get()) + self.bias.clone().unsqueeze::<2>();
        let mut state = Tensor::<2>::zeros([1, r], &device);
        let (mut previous, mut tokens, mut logits, mut states) = (anchor, Vec::new(), Vec::new(), Vec::new());
        for step in 0..steps {
            let inputs = Tensor::cat(vec![state.clone(), self.table_row(previous, &device)?], 1);
            let raw = fixed.clone().slice([step..step + 1, 0..3 * r]) + inputs.matmul(self.recurrent.get());
            let gate = sigmoid(raw.clone().slice([0..1, 0..r]));
            let candidate = raw.clone().slice([0..1, r..2 * r]).tanh();
            let latent = raw.slice([0..1, 2 * r..3 * r]).tanh();
            state = gate.clone() * state + gate.neg().add_scalar(1.0) * candidate;
            let bias = latent.matmul(self.fold.get()) + self.fold_bias.clone().unsqueeze::<2>();
            let row = softcap(base.clone().slice([step..step + 1, 0..vocab]) + bias, cap);
            let values = row.clone().into_data().try_to_vec::<f32>().map_err(super::model::backend)?;
            previous = choose(&values);
            if previous as usize >= vocab {
                return Err(InferError::InvalidRequest(format!("inkling: drafted token {previous} is outside the vocabulary")));
            }
            tokens.push(previous);
            logits.push(row);
            states.push(state.clone());
        }
        Ok((tokens, Tensor::cat(logits, 0), Tensor::cat(states, 0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fold_in_pieces_is_the_product() {
        // Two rows of three, a rank of two.
        let rows = [1.0f32, 2.0, 3.0, -1.0, 0.5, 0.0];
        let weight = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let bias = [0.5, -1.0, 2.0];
        let (folded, biases) = fold_rows(&rows, 3, &weight, &bias, 2);
        assert_eq!(folded, [4.0, 5.0, -1.0, 0.5]);
        assert_eq!(biases, [4.5, -1.0]);
    }

    #[test]
    fn columns_are_cut_from_each_row() {
        assert_eq!(columns(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 1, 3), [2.0, 3.0, 5.0, 6.0]);
    }
}

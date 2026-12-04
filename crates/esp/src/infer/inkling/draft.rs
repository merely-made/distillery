// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The multi-token prediction head (`mtp.safetensors`): a drafter that
//! proposes `block_size - 1` tokens in one pass (inkling-body P5, F27). Where
//! it runs is a setting, off by default (D41).
//!
//! The computation is that of vLLM's Inkling 2 drafter
//! (`vllm/models/inkling2/nvidia/dspark.py`, `nvidia/ops/dspark.py`,
//! `speculator.py`, `configs.py`, and the DFlash and DSpark speculators under
//! `vllm/v1/worker/gpu/spec_decode/`; Apache-2.0), read at commit `eca2dfec`,
//! in f32 without its bf16 rounding. The code is this crate's own.
//!
//! As each token is read, the main model hands over its running block state
//! before the visits `target_layer_ids` names and its final-norm output. Each
//! head layer mixes those by its row of `softmax(fuse_weight)`, norms the mix
//! and keeps keys and values from it; the last row, through the Markov head's
//! norm, gives `f_rnn` for the newest token. Only those are kept (a local
//! layer its window, plus the rows a rewind may need), not the states
//! themselves.
//!
//! A draft after `n` tokens: the anchor's normalized embedding, then
//! `block_size - 1` copies of `mask_embed`, at positions `n..n + block_size`;
//! each mask row predicts the token at its own position.

use burn::tensor::{Device, Tensor, TensorData};

use super::draft_block::{DraftLayer, Rotation, Shape};
use super::draft_config::DraftConfig;
use super::draft_file::DraftFile;
use super::draft_markov::MarkovHead;
use super::ops::{cut, norm};
use super::vision_hold::cpu;
use super::{Checkpoint, InklingSettings};
use crate::infer::InferError;

/// Where the prediction head runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftPlacement {
    /// Not at all: no state is captured and `mtp.safetensors` is not read.
    Off,
    /// On the CPU backend (needs feature `decoder-flex`); the main model's
    /// states are moved to it.
    Cpu,
    /// On the body's device.
    Body,
}

/// One draft. Tensors are on the head's device.
pub struct Draft {
    /// The greedy tokens, `block_size - 1` of them.
    pub tokens: Vec<u32>,
    /// The block's final-normed mask rows, `[drafted, hidden]`.
    pub hidden: Tensor<2>,
    /// The output embedding's scores for those rows, before the Markov bias
    /// and the soft-cap, `[drafted, vocab]`.
    pub base_logits: Tensor<2>,
    /// The scores the tokens were chosen from, `[drafted, vocab]`.
    pub logits: Tensor<2>,
    /// The Markov state after each step, `[drafted, markov_rank]`.
    pub states: Tensor<2>,
}

/// What a run keeps for the head, beside the main model's slots. Each ends at
/// the newest read position.
#[derive(Clone)]
pub(super) struct DraftState {
    /// Per head layer, `[kv heads, positions, width]`; a local layer keeps
    /// `sliding_window_size + spare`.
    keys: Vec<Option<Tensor<3>>>,
    values: Vec<Option<Tensor<3>>>,
    /// The Markov context of the newest `spare + 1` read tokens, `[rows,
    /// hidden]`; a draft reads the last.
    f_rnn: Option<Tensor<2>>,
}

pub(super) struct Drafter {
    config: DraftConfig,
    placement: DraftPlacement,
    device: Device,
    body: Device,
    shape: Shape,
    layers: Vec<DraftLayer>,
    norm: Tensor<1>,
    mask: Tensor<1>,
    /// Rows of `softmax(fuse_weight)`, each `[1, taps, 1]`; the last is the
    /// Markov head's.
    alpha: Vec<Tensor<3>>,
    markov: MarkovHead,
    softcap: f64,
    /// Positions kept beyond the window, for a rewind.
    spare: usize,
    opened: Opened,
}

/// What opening the head cost.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Opened {
    /// Wall time of the whole open, the fold included.
    pub seconds: f64,
    /// Of which the fold of `hidden_out` into the output embedding's rows.
    pub fold_seconds: f64,
    /// Bytes of the head's matrices and tables, on the head's device.
    pub bytes: usize,
}

/// `past` then `new` along `axis`, the newest `keep` of them when given.
fn joined<const D: usize>(past: Option<Tensor<D>>, new: Tensor<D>, axis: usize, keep: Option<usize>) -> Tensor<D> {
    let all = match past {
        Some(past) => Tensor::cat(vec![past, new], axis),
        None => new,
    };
    newest(all, axis, keep)
}

/// The newest `keep` of `x` along `axis`, or all of it.
fn newest<const D: usize>(x: Tensor<D>, axis: usize, keep: Option<usize>) -> Tensor<D> {
    let held = x.dims()[axis];
    match keep {
        Some(keep) if held > keep => {
            let mut ranges = x.dims().map(|size| 0..size);
            ranges[axis] = held - keep..held;
            x.slice(ranges)
        }
        _ => x,
    }
}

fn softmax_row(row: &[f32]) -> Vec<f32> {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = row.iter().map(|v| (v - top).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|v| v / sum).collect()
}

impl Drafter {
    /// Read the head when the settings place it; `None` when they do not.
    pub(super) fn open(
        checkpoint: &mut Checkpoint,
        settings: &InklingSettings,
        spare: usize,
        body: &Device,
    ) -> Result<Option<Self>, InferError> {
        let device = match settings.draft {
            DraftPlacement::Off => return Ok(None),
            DraftPlacement::Cpu => cpu("inkling drafting on the CPU")?,
            DraftPlacement::Body => body.clone(),
        };
        let started = std::time::Instant::now();
        let config = checkpoint.config().clone();
        let mut file = DraftFile::open(checkpoint.directory(), &config)?;
        let draft = config.mtp_config.clone().expect("DraftFile::open checks mtp_config");
        let hold = settings.ordinary;
        let layers: Vec<DraftLayer> =
            (0..draft.num_hidden_layers).map(|layer| DraftLayer::read(&mut file, layer, hold, &device)).collect::<Result<_, _>>()?;
        let vector = |values: Vec<f32>| {
            let length = values.len();
            Tensor::<1>::from_data(TensorData::new(values, [length]), &device)
        };
        let taps = draft.target_layer_ids.len();
        let fuse = file.f32("fuse_weight")?;
        let alpha = fuse
            .chunks_exact(taps)
            .map(|row| Tensor::from_data(TensorData::new(softmax_row(row), [1, taps, 1]), &device))
            .collect();
        let markov = MarkovHead::read(&mut file, checkpoint, draft.markov_rank, hold, &device)?;
        let opened = Opened {
            seconds: started.elapsed().as_secs_f64(),
            fold_seconds: markov.fold_seconds,
            bytes: markov.bytes() + layers.iter().map(DraftLayer::bytes).sum::<usize>(),
        };
        Ok(Some(Self {
            norm: vector(file.f32("norm.weight")?),
            mask: vector(file.f32("mask_embed")?),
            markov,
            opened,
            shape: Shape::of(&draft),
            softcap: config.text_config.final_logit_softcapping,
            placement: settings.draft,
            body: body.clone(),
            config: draft,
            layers,
            alpha,
            device,
            spare,
        }))
    }

    pub(super) fn opened(&self) -> Opened {
        self.opened
    }

    pub(super) fn new_state(&self) -> DraftState {
        let layers = self.config.num_hidden_layers;
        DraftState { keys: vec![None; layers], values: vec![None; layers], f_rnn: None }
    }

    /// The main-model visits whose running state is captured before they run.
    pub(super) fn captured_visits(&self) -> &[usize] {
        self.config.captured_visits()
    }

    fn here<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        match self.placement {
            DraftPlacement::Cpu => Tensor::from_data(x.into_data(), &self.device),
            _ => x,
        }
    }

    fn to_body<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        match self.placement {
            DraftPlacement::Cpu => Tensor::from_data(x.into_data(), &self.body),
            _ => x,
        }
    }

    /// `features` (`[tokens, taps, hidden]`, the body's device) mixed by
    /// `alpha` row `row` and normed by `weight`, `[tokens, hidden]`.
    fn mix(&self, features: Tensor<3>, row: usize, weight: &Tensor<1>) -> Tensor<2> {
        let [tokens, _, hidden] = features.dims();
        let mixed = (features * self.alpha[row].clone()).sum_dim(1).reshape([tokens, hidden]);
        norm(mixed, weight, self.config.rms_norm_eps)
    }

    /// Keep what the head needs from tokens read at `first..`; `features` is
    /// `[tokens, taps, hidden]` on the body's device.
    pub(super) fn append(&self, state: &mut DraftState, features: Tensor<3>, first: usize) {
        let features = self.here(features);
        let [tokens, taps, hidden] = features.dims();
        let rotation = Rotation::new(first, tokens, self.shape.width, self.config.rope_theta, &self.device);
        for (layer, weights) in self.layers.iter().enumerate() {
            let mixed = self.mix(features.clone(), layer, &weights.dflare_norm);
            let (key, value) = weights.context(mixed, &rotation, &self.shape);
            let keep = self.config.is_local(layer).then_some(self.config.sliding_window_size + self.spare);
            state.keys[layer] = Some(joined(state.keys[layer].take(), key, 1, keep));
            state.values[layer] = Some(joined(state.values[layer].take(), value, 1, keep));
        }
        let newest = tokens.min(self.spare + 1);
        let last = features.slice([tokens - newest..tokens, 0..taps, 0..hidden]);
        let f_rnn = self.mix(last, self.layers.len(), &self.markov.dflare_norm);
        state.f_rnn = Some(joined(state.f_rnn.take(), f_rnn, 0, Some(self.spare + 1)));
    }

    /// Drop the newest `drop` positions from `state`.
    pub(super) fn cut(&self, state: &mut DraftState, drop: usize) -> Result<(), ()> {
        for layer in 0..self.layers.len() {
            cut(&mut state.keys[layer], 1, drop)?;
            cut(&mut state.values[layer], 1, drop)?;
        }
        cut(&mut state.f_rnn, 0, drop)
    }

    /// Draft from `anchor` after `read` tokens. `anchor_row` is its normalized
    /// embedding on the body's device; `scores` gives the output embedding's
    /// raw scores for rows on the body's device; `choose` picks each token
    /// from its final scores.
    pub(super) fn draft(
        &self,
        state: &DraftState,
        read: usize,
        anchor: u32,
        anchor_row: Tensor<2>,
        scores: impl FnOnce(Tensor<2>) -> Tensor<2>,
        choose: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Result<Draft, InferError> {
        let block = self.config.block_size;
        let f_rnn = state
            .f_rnn
            .clone()
            .map(|rows| newest(rows, 0, Some(1)))
            .ok_or_else(|| InferError::InvalidRequest("inkling: a draft needs at least one read token".into()))?;
        if read + block > self.config.max_position_embeddings {
            return Err(InferError::InvalidRequest("inkling: a draft would pass the head's positions".into()));
        }
        let hidden = self.config.hidden_size;
        let masks = self.mask.clone().unsqueeze::<2>().expand([block - 1, hidden]);
        let mut x = Tensor::cat(vec![self.here(anchor_row), masks], 0);
        let rotation = Rotation::new(read, block, self.shape.width, self.config.rope_theta, &self.device);
        for (layer, weights) in self.layers.iter().enumerate() {
            // A local layer sees its window, not the spare rows behind it.
            let window = self.config.is_local(layer).then_some(self.config.sliding_window_size);
            let seen = |x: &Option<Tensor<3>>| x.clone().map(|x| newest(x, 1, window));
            let (keys, values) = (seen(&state.keys[layer]), seen(&state.values[layer]));
            x = weights.forward(x, (keys.as_ref(), values.as_ref()), &rotation, &self.shape);
        }
        let rows = norm(x, &self.norm, self.config.rms_norm_eps).slice([1..block, 0..hidden]);
        let base = self.here(scores(self.to_body(rows.clone())));
        let (tokens, logits, states) = self.markov.run(rows.clone(), base.clone(), f_rnn, anchor, self.softcap, choose)?;
        Ok(Draft { tokens, hidden: rows, base_logits: base, logits, states })
    }
}

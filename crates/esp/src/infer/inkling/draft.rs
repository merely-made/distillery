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
//! layer only its window), not the states themselves.
//!
//! A draft after `n` tokens: the anchor's normalized embedding, then
//! `block_size - 1` copies of `mask_embed`, at positions `n..n + block_size`;
//! each mask row predicts the token at its own position.

use burn::tensor::{Device, Tensor, TensorData};

use super::draft_block::{DraftLayer, Rotation, Shape};
use super::draft_config::DraftConfig;
use super::draft_file::DraftFile;
use super::draft_markov::MarkovHead;
use super::ops::norm;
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

/// What a run keeps for the head, beside the main model's slots.
#[derive(Clone)]
pub(super) struct DraftState {
    /// Per head layer, `[kv heads, positions, width]`.
    keys: Vec<Option<Tensor<3>>>,
    values: Vec<Option<Tensor<3>>>,
    /// The Markov context of the newest read token, `[1, hidden]`.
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
}

fn softmax_row(row: &[f32]) -> Vec<f32> {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = row.iter().map(|v| (v - top).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|v| v / sum).collect()
}

impl Drafter {
    /// Read the head when the settings place it; `None` when they do not.
    pub(super) fn open(checkpoint: &mut Checkpoint, settings: &InklingSettings, body: &Device) -> Result<Option<Self>, InferError> {
        let device = match settings.draft {
            DraftPlacement::Off => return Ok(None),
            DraftPlacement::Cpu => cpu("inkling drafting on the CPU")?,
            DraftPlacement::Body => body.clone(),
        };
        let config = checkpoint.config().clone();
        let mut file = DraftFile::open(checkpoint.directory(), &config)?;
        let draft = config.mtp_config.clone().expect("DraftFile::open checks mtp_config");
        let hold = settings.ordinary;
        let layers =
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
        Ok(Some(Self {
            norm: vector(file.f32("norm.weight")?),
            mask: vector(file.f32("mask_embed")?),
            markov: MarkovHead::read(&mut file, checkpoint, draft.markov_rank, hold, &device)?,
            shape: Shape::of(&draft),
            softcap: config.text_config.final_logit_softcapping,
            placement: settings.draft,
            body: body.clone(),
            config: draft,
            layers,
            alpha,
            device,
        }))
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
            let keep = self.config.is_local(layer).then_some(self.config.sliding_window_size);
            let joined = |past: Option<Tensor<3>>, new: Tensor<3>| {
                let all = match past {
                    Some(past) => Tensor::cat(vec![past, new], 1),
                    None => new,
                };
                let [heads, seen, width] = all.dims();
                match keep {
                    Some(keep) if seen > keep => all.slice([0..heads, seen - keep..seen, 0..width]),
                    _ => all,
                }
            };
            state.keys[layer] = Some(joined(state.keys[layer].take(), key));
            state.values[layer] = Some(joined(state.values[layer].take(), value));
        }
        let last = features.slice([tokens - 1..tokens, 0..taps, 0..hidden]);
        state.f_rnn = Some(self.mix(last, self.layers.len(), &self.markov.dflare_norm));
    }

    /// Draft from `anchor` after `read` tokens. `anchor_row` is its normalized
    /// embedding on the body's device; `scores` gives the output embedding's
    /// raw scores for rows on the body's device.
    pub(super) fn draft(
        &self,
        state: &DraftState,
        read: usize,
        anchor: u32,
        anchor_row: Tensor<2>,
        scores: impl FnOnce(Tensor<2>) -> Tensor<2>,
    ) -> Result<Draft, InferError> {
        let block = self.config.block_size;
        let f_rnn = state
            .f_rnn
            .clone()
            .ok_or_else(|| InferError::InvalidRequest("inkling: a draft needs at least one read token".into()))?;
        if read + block > self.config.max_position_embeddings {
            return Err(InferError::InvalidRequest("inkling: a draft would pass the head's positions".into()));
        }
        let hidden = self.config.hidden_size;
        let masks = self.mask.clone().unsqueeze::<2>().expand([block - 1, hidden]);
        let mut x = Tensor::cat(vec![self.here(anchor_row), masks], 0);
        let rotation = Rotation::new(read, block, self.shape.width, self.config.rope_theta, &self.device);
        for (layer, weights) in self.layers.iter().enumerate() {
            let context = (state.keys[layer].as_ref(), state.values[layer].as_ref());
            x = weights.forward(x, context, &rotation, &self.shape);
        }
        let rows = norm(x, &self.norm, self.config.rms_norm_eps).slice([1..block, 0..hidden]);
        let base = self.here(scores(self.to_body(rows.clone())));
        let (tokens, logits, states) = self.markov.run(rows.clone(), base.clone(), f_rnn, anchor, self.softcap)?;
        Ok(Draft { tokens, hidden: rows, base_logits: base, logits, states })
    }
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A run of layers, all of the body's or a stage's (inkling-body D52), and a
//! read through it: what crosses a cut is the running state, the saved block
//! inputs and the states the draft head reads (F30).

use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::{Device, Tensor, TensorData};

use super::super::experts::Experts;
use super::super::held::Weight;
use super::super::ops::{self, l2_clip, mix, norm, pick, rms};
use super::super::probe::{self, Cat};
use super::super::reach::Reach;
use super::super::stage::StagePass;
use super::super::weights::{Attention, InputNorms, KeyValueConv, Layer, Span};
use super::super::{InklingConfig, TextConfig};
use super::route::admit;
use crate::infer::InferError;

/// What one application of a layer keeps between reads.
#[derive(Clone, Default)]
pub(crate) struct Slot {
    /// `[kv heads, positions, width]`; a sliding layer keeps `window - 1 + spare`.
    pub keys: Option<Tensor<3>>,
    pub values: Option<Tensor<3>>,
    /// Key, value, post-attention and post-MLP convolution inputs, the newest
    /// `taps - 1 + spare`.
    pub tails: [Option<Tensor<2>>; 4],
}

/// What every layer shares during one read.
pub(crate) struct Step {
    position: usize,
    tokens: usize,
    /// `[tokens, 1, 1]`: the scale full-attention layers put on queries.
    log_scale: Tensor<3>,
    /// For full and for sliding layers.
    reach: [Option<Reach>; 2],
    spare: usize,
}

impl Step {
    pub(crate) fn new(text: &TextConfig, position: usize, tokens: usize, spare: usize, device: &Device) -> Self {
        let log_scale: Vec<f32> = (0..tokens)
            .map(|token| {
                let ratio = (position + token + 1) as f64 / text.log_scaling_n_floor as f64;
                (1.0 + text.log_scaling_alpha * ratio.max(1.0).ln()) as f32
            })
            .collect();
        Self {
            position,
            tokens,
            log_scale: Tensor::from_data(TensorData::new(log_scale, [tokens, 1, 1]), device),
            reach: [None, None],
            spare,
        }
    }
}

/// Layer visits, loop passes counted, before layer `layer` (which is outside
/// the loop or opens it).
pub(crate) fn visits_before(text: &TextConfig, layer: usize) -> usize {
    let (start, end) = (text.loop_config.core_start, text.loop_config.core_end);
    match layer <= start {
        true => layer,
        false => start + text.loop_config.num_passes * text.loop_layers() + layer.saturating_sub(end),
    }
}

pub(crate) struct Stack {
    pub config: InklingConfig,
    pub device: Device,
    pub weights: Span,
    /// Newest positions a rewind can drop exactly.
    pub spare: usize,
}

impl Stack {
    fn looped(&self) -> bool {
        self.weights.range.contains(&self.config.text_config.loop_config.core_start)
    }

    /// Slots a state of this run of layers holds.
    pub(crate) fn slots(&self) -> usize {
        let text = &self.config.text_config;
        let passes = if self.looped() { (text.loop_config.num_passes - 1) * text.loop_layers() } else { 0 };
        self.weights.range.len() + passes
    }

    fn slot(&self, layer: usize, pass: usize) -> usize {
        let (text, first) = (&self.config.text_config, self.weights.range.start);
        match pass {
            0 => layer - first,
            _ => self.weights.range.len() + (pass - 1) * text.loop_layers() + layer - text.loop_config.core_start,
        }
    }

    /// Read `pass` through these layers into `slots`. Each state before a
    /// visit `wanted` names is added to its captured list. The last run of
    /// layers answers with the final-norm output, `finished`.
    pub(crate) fn run(
        &self,
        experts: &Experts,
        pass: StagePass,
        slots: &mut [Slot],
        step: &mut Step,
        wanted: &[usize],
    ) -> Result<StagePass, InferError> {
        let text = &self.config.text_config;
        let range = self.weights.range.clone();
        let (start, end) = (text.loop_config.core_start, text.loop_config.core_end);
        let StagePass { hidden: mut x, mut saved, mut captured, .. } = pass;
        let mut visit = visits_before(text, range.start);

        let mut run = |layer: usize,
                       pass: usize,
                       messages: Option<Tensor<3>>,
                       x: &mut Tensor<2>,
                       saved: &mut Vec<Tensor<2>>|
         -> Result<(), InferError> {
            if wanted.contains(&visit) {
                captured.push(x.clone());
            }
            visit += 1;
            let slot = &mut slots[self.slot(layer, pass)];
            let next = self.layer(experts, layer, x.clone(), saved, messages, slot, step)?;
            if self.weights.layer(layer).boundary {
                saved.push(x.clone());
            }
            *x = next;
            Ok(())
        };

        for layer in range.start..start.min(range.end) {
            run(layer, 0, None, &mut x, &mut saved)?;
        }
        if self.looped() {
            let (entry, entry_saved) = (x.clone(), saved.clone());
            for layer in start..end {
                run(layer, 0, None, &mut x, &mut saved)?;
            }
            for pass in 1..text.loop_config.num_passes {
                // What the pass before left: the inputs it saved after its
                // first, then its last hidden state.
                let mut before: Vec<Tensor<2>> = saved[entry_saved.len() + 1..].to_vec();
                before.push(x);
                x = entry.clone();
                saved = entry_saved.clone();
                for layer in start..end {
                    let messages = mix(&before, &self.weights.message_queries[layer - start]);
                    run(layer, pass, Some(messages), &mut x, &mut saved)?;
                }
            }
        }
        for layer in end.max(range.start)..range.end {
            run(layer, 0, None, &mut x, &mut saved)?;
        }
        let Some((query, weight)) = &self.weights.output else {
            return Ok(StagePass { hidden: x, saved, captured, finished: false });
        };
        saved.push(x);
        let out = norm(pick(&mix(&saved, query), 0), weight, text.rms_norm_eps);
        Ok(StagePass { hidden: out, saved: Vec::new(), captured, finished: true })
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        experts: &Experts,
        index: usize,
        x: Tensor<2>,
        saved: &[Tensor<2>],
        messages: Option<Tensor<3>>,
        slot: &mut Slot,
        step: &mut Step,
    ) -> Result<Tensor<2>, InferError> {
        let w: &Layer = self.weights.layer(index);
        let epsilon = self.config.text_config.rms_norm_eps;
        let with = |last: &Tensor<2>| -> Vec<Tensor<2>> {
            saved.iter().cloned().chain([last.clone()]).collect()
        };
        // A message is admitted through its gate; without one the input passes.
        let admit = |gate: usize, x: Tensor<2>| -> Tensor<2> {
            match (&messages, &w.gates) {
                (Some(messages), Some(gates)) => admit(&gates[gate], x, pick(messages, gate), epsilon),
                _ => x,
            }
        };

        let mixed = w.attention_queries.as_ref().map(|queries| mix(&with(&x), queries));
        let inputs = match &w.input_norms {
            InputNorms::Shared(weight) => {
                let input = mixed.as_ref().map_or_else(|| x.clone(), |mixed| pick(mixed, 0));
                if messages.is_some() {
                    [0, 1, 2].map(|gate| norm(admit(gate, input.clone()), weight, epsilon))
                } else {
                    let input = norm(input, weight, epsilon);
                    [input.clone(), input.clone(), input]
                }
            }
            InputNorms::Each { query, key, value } => {
                let input = |index: usize| mixed.as_ref().map_or_else(|| x.clone(), |mixed| pick(mixed, index));
                [
                    norm(admit(0, input(0)), query, epsilon),
                    norm(admit(1, input(1)), key, epsilon),
                    norm(admit(2, input(2)), value, epsilon),
                ]
            }
        };

        let attended = {
            let _span = probe::span(Cat::Attention);
            self.attention(&w.attention, inputs, slot, step)
        };
        let attended = ops::conv(attended, &w.attention_conv, &mut slot.tails[2], step.spare);
        // A layer that opens a block drops its input from the stream and
        // leaves it among the saved inputs instead.
        let (stream, states) = if w.boundary {
            let mut states = with(&x);
            states.push(attended.clone());
            (attended, states)
        } else {
            let stream = x + attended;
            (stream.clone(), with(&stream))
        };
        let input = admit(3, pick(&mix(&states, &w.mlp_query), 0));
        let routed = self.experts_of(experts, index, norm(input, &w.mlp_norm, epsilon))?;
        Ok(stream + ops::conv(routed, &w.mlp_conv, &mut slot.tails[3], step.spare))
    }

    fn attention(&self, a: &Attention, inputs: [Tensor<2>; 3], slot: &mut Slot, step: &mut Step) -> Tensor<2> {
        let text = &self.config.text_config;
        let [query_input, key_input, value_input] = inputs;
        let (tokens, heads, kv_heads, width) = (step.tokens, a.heads, a.kv_heads, a.width);
        let log_scale = step.log_scale.clone();
        let positioned = |x: Tensor<3>| if a.sliding { x } else { x * log_scale.clone() };

        let query = query_input.clone().matmul(a.query.get()).reshape([tokens, heads, width]);
        let query = positioned(l2_clip(query * a.query_scale.clone(), text.qk_l2_clip_threshold)).swap_dims(0, 1);
        let spare = step.spare;
        let project = |input: Tensor<2>, weight: &Weight, conv: &KeyValueConv, tail: &mut Option<Tensor<2>>| {
            let projected = input.clone().matmul(weight.get());
            let projected = match conv {
                KeyValueConv::Fixed(taps) => ops::conv(projected, taps, tail, spare),
                KeyValueConv::Varying { fixed, project } => {
                    let [taps, _] = fixed.dims();
                    let varying = input.matmul(project.get()).reshape([tokens, kv_heads, taps]);
                    ops::varying_conv(projected, fixed, varying, tail, spare)
                }
            };
            projected.reshape([tokens, kv_heads, width])
        };
        let [key_tail, value_tail, ..] = &mut slot.tails;
        let key = project(key_input, &a.key, &a.key_conv, key_tail);
        let key = l2_clip(key, text.qk_l2_clip_threshold).swap_dims(0, 1);
        let value = project(value_input, &a.value, &a.value_conv, value_tail);
        let value = rms(value, text.rms_norm_eps).swap_dims(0, 1);
        let after = |past: Option<Tensor<3>>, new: Tensor<3>| match past {
            Some(past) => Tensor::cat(vec![past, new], 1),
            None => new,
        };
        let (held_keys, held_values) = (after(slot.keys.take(), key), after(slot.values.take(), value));
        let [_, held, _] = held_keys.dims();
        let window = a.sliding.then_some(text.sliding_window_size);
        // The spare rows behind the window are kept for a rewind, not read.
        let seen = window.map_or(held, |window| held.min(window - 1 + tokens));
        let newest = |x: &Tensor<3>, count: usize| x.clone().slice([0..kv_heads, held - count..held, 0..width]);
        let (keys, values) = (newest(&held_keys, seen), newest(&held_values, seen));

        let position = step.position;
        let reach = step.reach[usize::from(a.sliding)].get_or_insert_with(|| {
            let _span = probe::span(Cat::Masks);
            Reach::new(position, tokens, seen, a.extent, window, &self.device)
        });
        let shape = [heads, tokens, seen];
        let per_query_head = |x: Tensor<3>| match heads / kv_heads {
            1 => x,
            repeats => x
                .reshape([kv_heads, 1, seen, width])
                .expand([kv_heads, repeats, seen, width])
                .reshape([heads, seen, width]),
        };

        let scores = query
            .matmul(per_query_head(keys.clone()).swap_dims(1, 2))
            .mul_scalar((width as f64).powf(-0.5));
        // Each token mixes the trained bias-by-distance profiles per head.
        let relative = query_input.clone().matmul(a.relative.get()).reshape([tokens, heads, text.d_rel]);
        let relative = positioned(l2_clip(relative * a.relative_scale.clone(), text.rel_l2_clip_threshold));
        let bias = relative
            .reshape([tokens * heads, text.d_rel])
            .matmul(a.relative_profiles.clone())
            .reshape([tokens, heads, a.extent])
            .swap_dims(0, 1)
            .gather(2, reach.distance.clone().expand(shape))
            .mask_fill(reach.unbiased.clone().expand(shape), 0.0);
        let scores = (scores + bias).mask_fill(reach.hidden.clone().expand(shape), f32::NEG_INFINITY);
        // The sink is one more place to look, holding nothing.
        let sink = query_input.clone().matmul(a.sink.get()).swap_dims(0, 1).reshape([heads, tokens, 1]);
        let weights = softmax(Tensor::cat(vec![scores, sink], 2), 2).slice([0..heads, 0..tokens, 0..seen]);
        let mixed = weights
            .matmul(per_query_head(values.clone()))
            .swap_dims(0, 1)
            .reshape([tokens, heads * width]);
        let out = (mixed * sigmoid(query_input.matmul(a.gate.get()))).matmul(a.output.get());

        let keep = window.map_or(held, |window| held.min(window - 1 + spare));
        if keep > 0 {
            (slot.keys, slot.values) = (Some(newest(&held_keys, keep)), Some(newest(&held_values, keep)));
        }
        out
    }
}

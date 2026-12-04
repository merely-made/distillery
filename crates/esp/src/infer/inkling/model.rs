// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The text decoder's forward pass, in f32, one row of tokens at a time.
//!
//! Layers before the loop run once, the loop layers `num_passes` times, the
//! rest once. Every pass after the first restarts from the hidden state the
//! loop was entered with and reads the pass before it through messages. Each
//! application of a layer keeps its own keys, values and convolution tails, so
//! a state holds `layers + (passes - 1) * loop layers` slots.

use std::collections::BTreeMap;

use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::{Device, IndexingUpdateOp, Int, Tensor, TensorData};

use super::draft::{Draft, DraftState, Drafter};
use super::experts::Experts;
use super::held::Weight;
use super::image::Image;
use super::probe::{self, Cat};
use super::reach::Reach;
use super::ops::{self, l2_clip, mix, norm, pick, rms, softcap};
use super::weights::{Attention, InputNorms, KeyValueConv, Layer, MessageGate, Weights};
use super::vision_hold::Vision;
use super::{Checkpoint, InklingConfig, InklingSettings};
use crate::infer::InferError;
use crate::infer::decoder::body::{Body, ImageSlot};

pub struct InklingModel {
    config: InklingConfig,
    device: Device,
    weights: Weights,
    experts: Experts,
    vision: Vision,
    drafter: Option<Drafter>,
    eos: [u32; 1],
}

/// What one application of a layer keeps between reads.
#[derive(Clone, Default)]
struct Slot {
    /// `[kv heads, positions, width]`; a sliding layer keeps `window - 1`.
    keys: Option<Tensor<3>>,
    values: Option<Tensor<3>>,
    /// Key, value, post-attention and post-MLP convolution inputs.
    tails: [Option<Tensor<2>>; 4],
}

#[derive(Clone)]
pub struct InklingState {
    position: usize,
    slots: Vec<Slot>,
    /// The prediction head's context, when drafting is on.
    draft: Option<DraftState>,
}

/// What every layer shares during one read.
struct Step {
    position: usize,
    tokens: usize,
    /// `[tokens, 1, 1]`: the scale full-attention layers put on queries.
    log_scale: Tensor<3>,
    /// For full and for sliding layers.
    reach: [Option<Reach>; 2],
}

/// Vocabulary columns widened to f32 at once in [`InklingModel::scores`].
const UNEMBED_SLICE: usize = 32_768;

pub(super) fn backend(error: impl std::fmt::Debug) -> InferError {
    InferError::Backend(format!("inkling: {error:?}"))
}

impl InklingModel {
    /// Read every weight but the experts into memory on `device`.
    pub fn load(mut checkpoint: Checkpoint, settings: &InklingSettings, device: &Device) -> Result<Self, InferError> {
        let config = checkpoint.config().clone();
        let weights = Weights::read(&mut checkpoint, device, settings.ordinary)?;
        let drafter = Drafter::open(&mut checkpoint, settings, device)?;
        let experts = Experts::new(
            checkpoint,
            settings.expert_cache_bytes,
            settings.expert_host_cache_bytes,
            settings.experts,
            device.clone(),
        );
        let vision = Vision::new(settings, &config, device);
        vision.open(&experts)?;
        Ok(Self { eos: [config.eos_token_id], experts, vision, drafter, config, device: device.clone(), weights })
    }

    pub fn config(&self) -> &InklingConfig {
        &self.config
    }

    fn slot(&self, layer: usize, pass: usize) -> usize {
        let text = &self.config.text_config;
        match pass {
            0 => layer,
            _ => text.num_hidden_layers + (pass - 1) * text.loop_layers() + layer - text.loop_config.core_start,
        }
    }

    /// Token ids as input vectors, `[tokens, hidden]`. The rows come from the
    /// embedding in host memory.
    ///
    /// # Panics
    /// On an id outside the vocabulary.
    pub fn embed_row(&self, ids: Tensor<1, Int>) -> Tensor<2> {
        let _span = probe::span(Cat::Embed);
        let ids = ids.into_data().convert::<i64>().try_to_vec::<i64>().expect("token ids read back");
        let hidden = self.config.text_config.hidden_size;
        let mut rows = Vec::with_capacity(ids.len() * hidden);
        for id in &ids {
            rows.extend(self.weights.embed.row(*id).unwrap_or_else(|| panic!("inkling: token {id} is outside the vocabulary")));
        }
        let rows = Tensor::from_data(TensorData::new(rows, [ids.len(), hidden]), &self.device);
        norm(rows, &self.weights.embed_norm, self.config.text_config.rms_norm_eps)
    }

    /// Image tokens `image` takes.
    ///
    /// # Errors
    /// When it is over [`InklingSettings::max_image_tokens`]; the error names
    /// the limit.
    pub fn image_tokens(&self, image: &Image) -> Result<usize, InferError> {
        self.vision.tokens(image)
    }

    /// The vision encoder's rows for `images`, one per image token, first
    /// image first, on the body's device. For tests.
    #[doc(hidden)]
    pub fn image_rows(&self, images: &[Image]) -> Result<Tensor<2>, InferError> {
        images.iter().try_for_each(|image| self.vision.tokens(image).map(drop))?;
        self.vision.rows(&self.experts, images)
    }

    /// [`embed_row`](Self::embed_row) for a prompt with images. `ids` holds the
    /// config's `image_token_id` once for every token of every image, already
    /// repeated; the encoder's rows replace the embeddings at those positions,
    /// the first image's tokens first.
    ///
    /// # Errors
    /// When the vision encoder is off, an image is over the token limit, or
    /// the placeholders in `ids` are not exactly the images' tokens in number.
    /// Nothing is encoded in the last two cases.
    ///
    /// # Panics
    /// On an id outside the vocabulary.
    pub fn embed_with_images(&self, ids: Tensor<1, Int>, images: &[Image]) -> Result<Tensor<2>, InferError> {
        if images.iter().any(|image| !image.has_pixels()) {
            return Err(InferError::InvalidRequest("inkling: an image holds no pixels".into()));
        }
        let placeholder = i64::from(self.config.image_token_id);
        let at: Vec<i64> = ids
            .clone()
            .into_data()
            .convert::<i64>()
            .try_to_vec::<i64>()
            .map_err(backend)?
            .iter()
            .enumerate()
            .filter(|(_, id)| **id == placeholder)
            .map(|(position, _)| position as i64)
            .collect();
        let rows = self.embed_row(ids);
        if images.is_empty() && at.is_empty() {
            return Ok(rows);
        }
        let tokens = images.iter().map(|image| self.vision.tokens(image)).sum::<Result<usize, _>>()?;
        if tokens != at.len() {
            return Err(InferError::InvalidRequest(format!(
                "inkling: {} placeholders for {} images that take {tokens} image tokens",
                at.len(),
                images.len()
            )));
        }
        let [count, hidden] = rows.dims();
        let image_rows = self.vision.rows(&self.experts, images)?;
        // Placeholders keep nothing of their own row; the image rows are added
        // to zeros where they belong.
        let mut keep = vec![1.0f32; count];
        for &position in &at {
            keep[position as usize] = 0.0;
        }
        let keep = Tensor::<2>::from_data(TensorData::new(keep, [count, 1]), &self.device);
        let place = Tensor::<1, Int>::from_data(TensorData::new(at, [tokens]), &self.device);
        let images = Tensor::<2>::zeros([count, hidden], &self.device).select_assign(0, place, image_rows, IndexingUpdateOp::Add);
        Ok(rows * keep + images)
    }

    /// Read `input` (`[tokens, hidden]`) into `state` and return the final
    /// hidden state of each new token, `[tokens, hidden]`.
    pub fn read_row(&self, input: Tensor<2>, state: &mut InklingState) -> Result<Tensor<2>, InferError> {
        self.read_row_features(input, state).map(|(out, _)| out)
    }

    /// [`read_row`](Self::read_row), also returning, when drafting is on, the
    /// states the prediction head reads for each token, `[tokens, taps,
    /// hidden]` in `target_layer_ids` order. For tests.
    #[doc(hidden)]
    pub fn read_row_features(
        &self,
        input: Tensor<2>,
        state: &mut InklingState,
    ) -> Result<(Tensor<2>, Option<Tensor<3>>), InferError> {
        let _span = probe::span(Cat::Other);
        let text = &self.config.text_config;
        let [tokens, hidden] = input.dims();
        if tokens == 0 || hidden != text.hidden_size {
            return Err(InferError::InvalidRequest(format!("inkling: input is {tokens} by {hidden}")));
        }
        if state.position + tokens > text.model_max_length {
            return Err(InferError::InvalidRequest("inkling: past the context window".into()));
        }
        let log_scale: Vec<f32> = (0..tokens)
            .map(|token| {
                let ratio = (state.position + token + 1) as f64 / text.log_scaling_n_floor as f64;
                (1.0 + text.log_scaling_alpha * ratio.max(1.0).ln()) as f32
            })
            .collect();
        let mut step = Step {
            position: state.position,
            tokens,
            log_scale: Tensor::from_data(TensorData::new(log_scale, [tokens, 1, 1]), &self.device),
            reach: [None, None],
        };
        let (start, end) = (text.loop_config.core_start, text.loop_config.core_end);
        let first = state.position;
        let wanted = match (&self.drafter, &state.draft) {
            (Some(drafter), Some(_)) => drafter.captured_visits(),
            _ => &[],
        };
        // The running state before each wanted layer visit, loop passes counted.
        let (mut visit, mut captured) = (0usize, Vec::with_capacity(wanted.len() + 1));

        let mut x = input;
        // The inputs of the layers that open a block, in order.
        let mut saved: Vec<Tensor<2>> = Vec::new();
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
            let slot = &mut state.slots[self.slot(layer, pass)];
            let next = self.layer(layer, x.clone(), saved, messages, slot, &mut step)?;
            if self.weights.layers[layer].boundary {
                saved.push(x.clone());
            }
            *x = next;
            Ok(())
        };

        for layer in 0..start {
            run(layer, 0, None, &mut x, &mut saved)?;
        }
        let (entry, entry_saved) = (x.clone(), saved.clone());
        for layer in start..end {
            run(layer, 0, None, &mut x, &mut saved)?;
        }
        for pass in 1..text.loop_config.num_passes {
            // What the pass before left: the inputs it saved after its first,
            // then its last hidden state.
            let mut before: Vec<Tensor<2>> = saved[entry_saved.len() + 1..].to_vec();
            before.push(x);
            x = entry.clone();
            saved = entry_saved.clone();
            for layer in start..end {
                let messages = mix(&before, &self.weights.message_queries[layer - start]);
                run(layer, pass, Some(messages), &mut x, &mut saved)?;
            }
        }
        for layer in end..text.num_hidden_layers {
            run(layer, 0, None, &mut x, &mut saved)?;
        }
        state.position += tokens;

        saved.push(x);
        let out = pick(&mix(&saved, &self.weights.output_query), 0);
        let out = norm(out, &self.weights.norm, text.rms_norm_eps);
        let features = match (&self.drafter, &mut state.draft) {
            (Some(drafter), Some(draft)) => {
                captured.push(out.clone());
                let features = Tensor::stack::<3>(captured, 1);
                drafter.append(draft, features.clone(), first);
                Some(features)
            }
            _ => None,
        };
        Ok((out, features))
    }

    /// Draft `block_size - 1` tokens with the prediction head after the tokens
    /// `state` has read, `anchor` being the next token, not yet read.
    ///
    /// # Errors
    /// When drafting is off, nothing has been read, `anchor` is outside the
    /// vocabulary, or the block would pass the head's positions.
    pub fn draft(&self, state: &InklingState, anchor: u32) -> Result<Draft, InferError> {
        let (Some(drafter), Some(draft)) = (&self.drafter, &state.draft) else {
            return Err(InferError::Unsupported {
                feature: "inkling drafting".into(),
                detail: "the prediction head is off (InklingSettings::draft)".into(),
            });
        };
        if anchor as usize >= self.vocab_size() {
            return Err(InferError::InvalidRequest(format!("inkling: token {anchor} is outside the vocabulary")));
        }
        let ids = Tensor::<1, Int>::from_data(TensorData::new(vec![i64::from(anchor)], [1]), &self.device);
        drafter.draft(draft, state.position, anchor, self.embed_row(ids), |rows| self.logits(rows))
    }

    /// Scores over the vocabulary for final hidden states, `[tokens, vocab]`.
    pub fn scores(&self, hidden: Tensor<2>) -> Tensor<2> {
        softcap(self.logits(hidden), self.config.text_config.final_logit_softcapping)
    }

    /// The output embedding's scores before the soft-cap.
    fn logits(&self, hidden: Tensor<2>) -> Tensor<2> {
        let _span = probe::span(Cat::Scores);
        // Widened a slice of the vocabulary at a time, so the f32 copy stays small.
        let unembed: &Weight = &self.weights.unembed;
        let width = unembed.width();
        let parts = (0..width)
            .step_by(UNEMBED_SLICE)
            .map(|from| hidden.clone().matmul(unembed.columns(from, (from + UNEMBED_SLICE).min(width))))
            .collect();
        Tensor::cat(parts, 1)
    }

    fn layer(
        &self,
        index: usize,
        x: Tensor<2>,
        saved: &[Tensor<2>],
        messages: Option<Tensor<3>>,
        slot: &mut Slot,
        step: &mut Step,
    ) -> Result<Tensor<2>, InferError> {
        let w: &Layer = &self.weights.layers[index];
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
        let attended = ops::conv(attended, &w.attention_conv, &mut slot.tails[2]);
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
        let routed = self.experts_of(index, norm(input, &w.mlp_norm, epsilon))?;
        Ok(stream + ops::conv(routed, &w.mlp_conv, &mut slot.tails[3]))
    }

    fn attention(&self, a: &Attention, inputs: [Tensor<2>; 3], slot: &mut Slot, step: &mut Step) -> Tensor<2> {
        let text = &self.config.text_config;
        let [query_input, key_input, value_input] = inputs;
        let (tokens, heads, kv_heads, width) = (step.tokens, a.heads, a.kv_heads, a.width);
        let log_scale = step.log_scale.clone();
        let positioned = |x: Tensor<3>| if a.sliding { x } else { x * log_scale.clone() };

        let query = query_input.clone().matmul(a.query.get()).reshape([tokens, heads, width]);
        let query = positioned(l2_clip(query * a.query_scale.clone(), text.qk_l2_clip_threshold)).swap_dims(0, 1);
        let project = |input: Tensor<2>, weight: &Weight, conv: &KeyValueConv, tail: &mut Option<Tensor<2>>| {
            let projected = input.clone().matmul(weight.get());
            let projected = match conv {
                KeyValueConv::Fixed(taps) => ops::conv(projected, taps, tail),
                KeyValueConv::Varying { fixed, project } => {
                    let [taps, _] = fixed.dims();
                    let varying = input.matmul(project.get()).reshape([tokens, kv_heads, taps]);
                    ops::varying_conv(projected, fixed, varying, tail)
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
        let (keys, values) = (after(slot.keys.take(), key), after(slot.values.take(), value));
        let [_, seen, _] = keys.dims();

        let window = a.sliding.then_some(text.sliding_window_size);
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

        let keep = window.map_or(seen, |window| seen.min(window - 1));
        if keep > 0 {
            let kept = |x: Tensor<3>| x.slice([0..kv_heads, seen - keep..seen, 0..width]);
            (slot.keys, slot.values) = (Some(kept(keys)), Some(kept(values)));
        }
        out
    }

    /// The routed experts' answer for each token of `x`.
    fn experts_of(&self, layer: usize, x: Tensor<2>) -> Result<Tensor<2>, InferError> {
        let text = &self.config.text_config;
        let w = &self.weights.layers[layer];
        let [tokens, hidden] = x.dims();
        let (experts, chosen, intermediate) = (text.n_routed_experts, text.num_experts_per_tok, text.intermediate_size);
        let router = probe::span(Cat::Router);
        let scores = sigmoid(x.clone().matmul(w.router.get())).into_data().try_to_vec::<f32>().map_err(backend)?;
        drop(router);
        let topk = probe::span(Cat::TopK);
        // Per expert: the tokens routed to it and each one's weight.
        let mut routed: BTreeMap<usize, (Vec<i64>, Vec<f32>)> = BTreeMap::new();
        for token in 0..tokens {
            let row = &scores[token * experts..(token + 1) * experts];
            let mut order: Vec<usize> = (0..experts).collect();
            order.sort_by(|&a, &b| (row[b] + w.router_bias[b]).total_cmp(&(row[a] + w.router_bias[a])));
            let total: f32 = order[..chosen].iter().map(|&expert| row[expert]).sum();
            for &expert in &order[..chosen] {
                let entry = routed.entry(expert).or_default();
                entry.0.push(token as i64);
                entry.1.push(row[expert] / (total + 1e-20) * text.route_scale as f32);
            }
        }
        drop(topk);
        let _span = probe::span(Cat::ExpertMul);
        let mut out = Tensor::<2>::zeros([tokens, hidden], &self.device);
        for (expert, (tokens_of, weights)) in routed {
            let held = self.experts.get(layer, expert)?;
            let count = tokens_of.len();
            let rows = Tensor::<1, Int>::from_data(TensorData::new(tokens_of, [count]), &self.device);
            let both = x.clone().select(0, rows.clone()).matmul(held.gate_up.clone());
            let gate = both.clone().slice([0..count, 0..intermediate]);
            let up = both.slice([0..count, intermediate..2 * intermediate]);
            let inner = softcap(gate.clone(), text.mlp_gate_softcap) * sigmoid(gate) * softcap(up, text.mlp_up_softcap);
            let weights = Tensor::<2>::from_data(TensorData::new(weights, [count, 1]), &self.device);
            out = out.select_assign(0, rows, inner.matmul(held.down.clone()) * weights, IndexingUpdateOp::Add);
        }
        Ok(out)
    }
}

/// `(1 - forget) * x + gain * message`, both gates read from the pair.
fn admit(gate: &MessageGate, x: Tensor<2>, message: Tensor<2>, epsilon: f64) -> Tensor<2> {
    let pair = Tensor::cat(vec![rms(x.clone(), epsilon), rms(message.clone(), epsilon)], 1);
    let inner = pair.matmul(gate.down.get());
    let forget = inner.clone().matmul(gate.forget.get()).tanh();
    let gain = inner.matmul(gate.gain.get()).tanh();
    (forget.neg().add_scalar(1.0)) * x + gain * message
}

impl Body for InklingModel {
    type State = InklingState;

    fn device(&self) -> Device {
        self.device.clone()
    }
    fn vocab_size(&self) -> usize {
        self.config.text_config.unpadded_vocab_size
    }
    fn context_window(&self) -> usize {
        self.config.text_config.model_max_length
    }
    fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }
    fn new_state(&self) -> InklingState {
        let text = &self.config.text_config;
        let slots = text.num_hidden_layers + (text.loop_config.num_passes - 1) * text.loop_layers();
        InklingState {
            position: 0,
            slots: vec![Slot::default(); slots],
            draft: self.drafter.as_ref().map(Drafter::new_state),
        }
    }
    fn position(&self, state: &InklingState) -> usize {
        state.position
    }
    fn embed(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        let [rows, tokens] = ids.dims();
        self.embed_row(ids.reshape([rows * tokens])).reshape([rows, tokens, self.config.text_config.hidden_size])
    }
    fn image_slot(&self, image: &Image) -> Result<ImageSlot, InferError> {
        Ok(ImageSlot { placeholder: self.config.image_token_id, tokens: self.vision.tokens(image)? })
    }
    fn read_prompt(&self, ids: Tensor<2, Int>, images: &[Image], state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        let [rows, tokens] = ids.dims();
        if rows != 1 {
            return Err(InferError::InvalidRequest("inkling: one row at a time".into()));
        }
        let hidden = self.config.text_config.hidden_size;
        let input = self.embed_with_images(ids.reshape([tokens]), images)?;
        self.read_embedded(input.reshape([1, tokens, hidden]), state)
    }
    fn read_embedded(&self, input: Tensor<3>, state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        let [rows, tokens, hidden] = input.dims();
        if rows != 1 {
            return Err(InferError::InvalidRequest("inkling: one row at a time".into()));
        }
        let read = self.read_row(input.reshape([tokens, hidden]), state)?;
        let last = read.slice([tokens - 1..tokens, 0..hidden]);
        Ok(self.scores(last).reshape([1, 1, self.vocab_size()]))
    }
}

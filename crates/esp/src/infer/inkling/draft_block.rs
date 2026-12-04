// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! One layer of the head: its context keys and values from the main model's
//! mixed states, and its pass over the block. As vLLM's `Inkling2DraftLayer`,
//! `Inkling2DraftSelfAttention` and the `qk_norm_rope_` and `rope_` kernels
//! compute them (vLLM `nvidia/dspark.py`, `nvidia/ops/dspark.py`, commit
//! `eca2dfec`, Apache-2.0), in f32.
//!
//! Pre-norm: `x += attention(input_norm(x))`, then `x += mlp(post_norm(x))`.
//! Queries and block keys are normed per head and rotated at their positions;
//! context keys the same with their own norm; values raw. Every block row sees
//! the context (the last `sliding_window_size` positions in a local layer)
//! and the whole block, in both directions.

use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Device, Tensor, TensorData};

use super::draft_config::DraftConfig;
use super::draft_file::DraftFile;
use super::held::{OrdinaryHold, Weight};
use super::ops::{norm, rms};
use crate::infer::InferError;

/// The neox rotation for a run of positions: cos and sin, `[tokens, 1, half]`.
pub(super) struct Rotation {
    cos: Tensor<3>,
    sin: Tensor<3>,
}

impl Rotation {
    /// Angles as vLLM's `get_rope` table holds them: `position * theta^(-2i / width)`
    /// in f32, cos in the first half of a row and sin in the second.
    pub(super) fn new(first: usize, count: usize, width: usize, theta: f64, device: &Device) -> Self {
        let half = width / 2;
        let inverse: Vec<f32> =
            (0..half).map(|i| 1.0 / (theta as f32).powf((2 * i) as f32 / width as f32)).collect();
        let (mut cos, mut sin) = (Vec::with_capacity(count * half), Vec::with_capacity(count * half));
        for position in first..first + count {
            for frequency in &inverse {
                let angle = position as f32 * frequency;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        let shape = [count, 1, half];
        Self {
            cos: Tensor::from_data(TensorData::new(cos, shape), device),
            sin: Tensor::from_data(TensorData::new(sin, shape), device),
        }
    }

    /// Rotate `x`, `[tokens, heads, width]`, by halves.
    pub(super) fn apply(&self, x: Tensor<3>) -> Tensor<3> {
        let [tokens, heads, width] = x.dims();
        let half = width / 2;
        let first = x.clone().slice([0..tokens, 0..heads, 0..half]);
        let second = x.slice([0..tokens, 0..heads, half..width]);
        let (cos, sin) = (self.cos.clone(), self.sin.clone());
        Tensor::cat(
            vec![
                first.clone() * cos.clone() - second.clone() * sin.clone(),
                second * cos + first * sin,
            ],
            2,
        )
    }
}

pub(super) struct DraftLayer {
    input_norm: Tensor<1>,
    post_norm: Tensor<1>,
    pub(super) dflare_norm: Tensor<1>,
    query_norm: Tensor<1>,
    key_norm: Tensor<1>,
    context_key_norm: Tensor<1>,
    query: Weight,
    key: Weight,
    value: Weight,
    context_key: Weight,
    context_value: Weight,
    output: Weight,
    gate: Weight,
    up: Weight,
    down: Weight,
}

/// Sizes every layer shares.
pub(super) struct Shape {
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub epsilon: f64,
}

impl Shape {
    pub(super) fn of(config: &DraftConfig) -> Self {
        Self {
            heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            width: config.head_dim,
            epsilon: config.rms_norm_eps,
        }
    }
}

/// RMS norm per head with a learned scale: `x` is `[tokens, heads, width]`.
fn head_norm(x: Tensor<3>, weight: &Tensor<1>, epsilon: f64) -> Tensor<3> {
    rms(x, epsilon) * weight.clone().unsqueeze::<3>()
}

impl DraftLayer {
    pub(super) fn read(file: &mut DraftFile, layer: usize, hold: OrdinaryHold, device: &Device) -> Result<Self, InferError> {
        let p = format!("layers.{layer}.");
        let mut vector = |name: &str| -> Result<Tensor<1>, InferError> {
            let values = file.f32(&format!("{p}{name}.weight"))?;
            let length = values.len();
            Ok(Tensor::from_data(TensorData::new(values, [length]), device))
        };
        let (input_norm, post_norm, dflare_norm) =
            (vector("input_layernorm")?, vector("post_attention_layernorm")?, vector("dflare_norm")?);
        let (query_norm, key_norm, context_key_norm) =
            (vector("self_attn.q_norm")?, vector("self_attn.k_norm")?, vector("self_attn.k_norm_ctx")?);
        let mut weight = |name: &str| -> Result<Weight, InferError> {
            let (rows, columns, values) = file.matrix(&format!("{p}{name}.weight"))?;
            Weight::new(values, rows, columns, hold, device)
        };
        Ok(Self {
            input_norm,
            post_norm,
            dflare_norm,
            query_norm,
            key_norm,
            context_key_norm,
            query: weight("self_attn.q_proj")?,
            key: weight("self_attn.k_proj")?,
            value: weight("self_attn.v_proj")?,
            context_key: weight("self_attn.k_proj_ctx")?,
            context_value: weight("self_attn.v_proj_ctx")?,
            output: weight("self_attn.o_proj")?,
            gate: weight("mlp.gate_proj")?,
            up: weight("mlp.up_proj")?,
            down: weight("mlp.down_proj")?,
        })
    }

    /// Bytes the layer's matrices hold (the norms' few thousand floats aside).
    pub(super) fn bytes(&self) -> usize {
        let matrices = [&self.query, &self.key, &self.value, &self.context_key, &self.context_value, &self.output, &self.gate, &self.up, &self.down];
        matrices.iter().map(|weight| weight.bytes()).sum()
    }

    /// Keys and values for context rows `mixed` (`[tokens, hidden]`, already
    /// mixed and through `dflare_norm`), each `[kv heads, tokens, width]`.
    pub(super) fn context(&self, mixed: Tensor<2>, rotation: &Rotation, s: &Shape) -> (Tensor<3>, Tensor<3>) {
        let [tokens, _] = mixed.dims();
        let key = mixed.clone().matmul(self.context_key.get()).reshape([tokens, s.kv_heads, s.width]);
        let key = rotation.apply(head_norm(key, &self.context_key_norm, s.epsilon));
        let value = mixed.matmul(self.context_value.get()).reshape([tokens, s.kv_heads, s.width]);
        (key.swap_dims(0, 1), value.swap_dims(0, 1))
    }

    /// The layer over the block's residual stream `x`, `[block, hidden]`, with
    /// the context's keys and values (`None` before any token is read).
    pub(super) fn forward(
        &self,
        x: Tensor<2>,
        context: (Option<&Tensor<3>>, Option<&Tensor<3>>),
        rotation: &Rotation,
        s: &Shape,
    ) -> Tensor<2> {
        let attended = self.attention(norm(x.clone(), &self.input_norm, s.epsilon), context, rotation, s);
        let x = x + attended;
        let inner = norm(x.clone(), &self.post_norm, s.epsilon);
        let mixed = silu(inner.clone().matmul(self.gate.get())) * inner.matmul(self.up.get());
        x + mixed.matmul(self.down.get())
    }

    fn attention(
        &self,
        x: Tensor<2>,
        context: (Option<&Tensor<3>>, Option<&Tensor<3>>),
        rotation: &Rotation,
        s: &Shape,
    ) -> Tensor<2> {
        let [tokens, _] = x.dims();
        let (heads, kv_heads, width) = (s.heads, s.kv_heads, s.width);
        let query = x.clone().matmul(self.query.get()).reshape([tokens, heads, width]);
        let query = rotation.apply(head_norm(query, &self.query_norm, s.epsilon)).swap_dims(0, 1);
        let key = x.clone().matmul(self.key.get()).reshape([tokens, kv_heads, width]);
        let key = rotation.apply(head_norm(key, &self.key_norm, s.epsilon)).swap_dims(0, 1);
        let value = x.matmul(self.value.get()).reshape([tokens, kv_heads, width]).swap_dims(0, 1);
        let joined = |past: Option<&Tensor<3>>, block: Tensor<3>| match past {
            Some(past) => Tensor::cat(vec![past.clone(), block], 1),
            None => block,
        };
        let (keys, values) = (joined(context.0, key), joined(context.1, value));
        let [_, seen, _] = keys.dims();
        let per_query_head = |x: Tensor<3>| match heads / kv_heads {
            1 => x,
            repeats => x
                .reshape([kv_heads, 1, seen, width])
                .expand([kv_heads, repeats, seen, width])
                .reshape([heads, seen, width]),
        };
        let scores = query
            .matmul(per_query_head(keys).swap_dims(1, 2))
            .mul_scalar((width as f64).powf(-0.5));
        let mixed = softmax(scores, 2)
            .matmul(per_query_head(values))
            .swap_dims(0, 1)
            .reshape([tokens, heads * width]);
        mixed.matmul(self.output.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_zero_does_not_turn_and_a_turn_keeps_length() {
        let device = Device::flex();
        let x = Tensor::<3>::from_data(TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [1, 1, 4]), &device);
        let still = Rotation::new(0, 1, 4, 10_000.0, &device).apply(x.clone());
        assert_eq!(still.into_data().try_to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
        let turned = Rotation::new(7, 1, 4, 10_000.0, &device).apply(x).into_data().try_to_vec::<f32>().unwrap();
        // Pairs (0, 2) and (1, 3) turn by 7 and 7/100 radians.
        let (cos, sin) = (7f32.cos(), 7f32.sin());
        assert!((turned[0] - (cos - 3.0 * sin)).abs() < 1e-5);
        assert!((turned[2] - (3.0 * cos + sin)).abs() < 1e-5);
        let length: f32 = turned.iter().map(|v| v * v).sum();
        assert!((length - 30.0).abs() < 1e-4);
    }
}

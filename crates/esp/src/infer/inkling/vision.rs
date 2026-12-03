// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The vision encoder and its merger, in f32 (inkling-body P4, F22). One image
//! at a time: its blocks become patches, each patch is embedded and given its
//! sampled position, a class token goes in front, and the sequence runs
//! through pre-norm layers with layer scale, axial rotary positions and exact
//! GELU. The merger joins each token's `merge * merge` patch states and maps
//! them to the text model's width. The class token is read by the layers and
//! not kept.
//!
//! Attention is computed one head at a time and, inside a head, over chunks of
//! queries sized so that a chunk's scores take at most `score_bytes`, so memory
//! stays bounded however large the image is.

use burn::tensor::activation::softmax;
use burn::tensor::{Device, Tensor, TensorData};

use super::image::Image;
use super::names::VISION;
use super::vision_position::{patch_cells, rotary, sampled};
use super::{Checkpoint, VisionConfig};
use crate::infer::InferError;

/// The most bytes one tensor may take in the file.
const TENSOR_LIMIT: usize = 1 << 30;

struct Linear {
    /// `[in, out]`.
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
}

impl Linear {
    fn apply(&self, x: Tensor<2>) -> Tensor<2> {
        let y = x.matmul(self.weight.clone());
        match &self.bias {
            Some(bias) => y + bias.clone().unsqueeze::<2>(),
            None => y,
        }
    }
}

struct LayerNorm {
    weight: Tensor<1>,
    bias: Tensor<1>,
    epsilon: f64,
}

impl LayerNorm {
    /// Mean and (biased) variance over the last dimension, as `nn.LayerNorm`.
    fn apply(&self, x: Tensor<2>) -> Tensor<2> {
        let centered = x.clone() - x.mean_dim(1);
        let scale = centered.clone().square().mean_dim(1).add_scalar(self.epsilon).sqrt().recip();
        centered * scale * self.weight.clone().unsqueeze::<2>() + self.bias.clone().unsqueeze::<2>()
    }
}

/// Exact GELU, `x * Phi(x)`.
fn gelu(x: Tensor<2>) -> Tensor<2> {
    x.clone().mul_scalar(0.5) * x.mul_scalar(std::f64::consts::FRAC_1_SQRT_2).erf().add_scalar(1.0)
}

/// Cosines and sines for each sequence position, `[positions, 1, head_dim]`.
struct Rope {
    cos: Tensor<3>,
    sin: Tensor<3>,
}

impl Rope {
    /// `x * cos + rotated(x) * sin`, where a channel pair `(a, b)` rotates to
    /// `(-b, a)`. `x` is `[positions, heads, head_dim]`.
    fn apply(&self, x: Tensor<3>) -> Tensor<3> {
        let [positions, heads, width] = x.dims();
        let pairs = x.clone().reshape([positions, heads, width / 2, 2]);
        let first = pairs.clone().slice([0..positions, 0..heads, 0..width / 2, 0..1]);
        let second = pairs.slice([0..positions, 0..heads, 0..width / 2, 1..2]);
        let rotated = Tensor::cat(vec![second.neg(), first], 3).reshape([positions, heads, width]);
        x * self.cos.clone() + rotated * self.sin.clone()
    }
}

struct Layer {
    norm_before: LayerNorm,
    norm_after: LayerNorm,
    scale_before: Tensor<1>,
    scale_after: Tensor<1>,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    up: Linear,
    down: Linear,
}

pub(super) struct VisionEncoder {
    config: VisionConfig,
    score_bytes: usize,
    /// The class token with its own position added, `[1, width]`.
    class: Tensor<2>,
    /// `[3 * patch * patch, width]`.
    patch: Tensor<2>,
    /// `[side * side, width]`, row-major, on the host.
    position: Vec<f32>,
    norm_in: LayerNorm,
    layers: Vec<Layer>,
    /// `[merge * merge * width, hidden]` and `[hidden, text width]`.
    merge_in: Tensor<2>,
    merge_out: Tensor<2>,
    device: Device,
}

struct Reader<'a> {
    checkpoint: &'a mut Checkpoint,
    device: &'a Device,
}

impl Reader<'_> {
    fn values(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), InferError> {
        let name = format!("{VISION}{name}");
        Ok((self.checkpoint.shape(&name)?, self.checkpoint.read_f32(&name, TENSOR_LIMIT)?))
    }

    fn vector(&mut self, name: &str) -> Result<Tensor<1>, InferError> {
        let (_, values) = self.values(name)?;
        let length = values.len();
        Ok(Tensor::from_data(TensorData::new(values, [length]), self.device))
    }

    /// A stored `[out, in]` matrix held `[in, out]`.
    fn matrix(&mut self, name: &str) -> Result<Tensor<2>, InferError> {
        let (shape, values) = self.values(name)?;
        let rows = shape[0];
        let columns = values.len() / rows.max(1);
        Ok(Tensor::<2>::from_data(TensorData::new(values, [rows, columns]), self.device).swap_dims(0, 1))
    }

    fn linear(&mut self, name: &str, biased: bool) -> Result<Linear, InferError> {
        Ok(Linear {
            weight: self.matrix(&format!("{name}.weight"))?,
            bias: if biased { Some(self.vector(&format!("{name}.bias"))?) } else { None },
        })
    }

    fn norm(&mut self, name: &str, epsilon: f64) -> Result<LayerNorm, InferError> {
        Ok(LayerNorm {
            weight: self.vector(&format!("{name}.weight"))?,
            bias: self.vector(&format!("{name}.bias"))?,
            epsilon,
        })
    }
}

impl VisionEncoder {
    /// Read the encoder's weights from `checkpoint` onto `device`, as f32.
    /// `score_bytes` bounds the attention scores held at once.
    pub(super) fn read(checkpoint: &mut Checkpoint, device: &Device, score_bytes: usize) -> Result<Self, InferError> {
        let config = checkpoint.config().vision_config.clone();
        let epsilon = config.layer_norm_eps;
        let mut r = Reader { checkpoint, device };

        let embeddings = "backbone.embeddings";
        let (_, class) = r.values(&format!("{embeddings}.class_embedding"))?;
        let (_, class_position) = r.values(&format!("{embeddings}.cls_position_embedding"))?;
        let class: Vec<f32> = class.iter().zip(&class_position).map(|(a, b)| a + b).collect();
        let width = class.len();
        let (_, position) = r.values(&format!("{embeddings}.position_embedding"))?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer in 0..config.num_hidden_layers {
            let p = format!("backbone.layers.{layer}");
            layers.push(Layer {
                norm_before: r.norm(&format!("{p}.ln_1"), epsilon)?,
                norm_after: r.norm(&format!("{p}.ln_2"), epsilon)?,
                scale_before: r.vector(&format!("{p}.ls_1.gamma"))?,
                scale_after: r.vector(&format!("{p}.ls_2.gamma"))?,
                query: r.linear(&format!("{p}.self_attn.q_proj"), true)?,
                key: r.linear(&format!("{p}.self_attn.k_proj"), true)?,
                value: r.linear(&format!("{p}.self_attn.v_proj"), true)?,
                output: r.linear(&format!("{p}.self_attn.out_proj"), true)?,
                up: r.linear(&format!("{p}.mlp.c_fc"), true)?,
                down: r.linear(&format!("{p}.mlp.c_proj"), true)?,
            });
        }
        Ok(Self {
            class: Tensor::from_data(TensorData::new(class, [1, width]), device),
            patch: r.matrix(&format!("{embeddings}.patch_embedding.weight"))?,
            position,
            norm_in: r.norm("backbone.ln_pre", epsilon)?,
            layers,
            merge_in: r.matrix("proj_in.weight")?,
            merge_out: r.matrix("proj_out.weight")?,
            device: device.clone(),
            score_bytes,
            config,
        })
    }

    /// Each token's patches as rows of `[patch rows, patch columns, 3]` pixels,
    /// the tokens' blocks in raster order and a block's patches in raster order.
    fn patch_pixels(&self, blocks: &[f32], tokens: usize) -> Vec<f32> {
        let v = &self.config;
        let (merge, patch, block) = (v.adapter_merge_size, v.native_patch_size, v.block_size());
        let mut out = Vec::with_capacity(blocks.len());
        for token in 0..tokens {
            for row in 0..merge {
                for column in 0..merge {
                    for y in 0..patch {
                        let from = ((token * block + row * patch + y) * block + column * patch) * 3;
                        out.extend_from_slice(&blocks[from..from + patch * 3]);
                    }
                }
            }
        }
        out
    }

    /// The text-width rows for `image`, one per image token, `[tokens, text
    /// width]`, on this encoder's device.
    pub(super) fn encode(&self, image: &Image) -> Tensor<2> {
        let v = &self.config;
        let (merge, patch) = (v.adapter_merge_size, v.native_patch_size);
        let width = v.hidden_size;
        let head_dim = width / v.num_attention_heads;
        let blocks = image.blocks(v.block_size());
        let tokens = blocks.rows * blocks.columns;
        let cells = patch_cells(blocks.rows, blocks.columns, merge);
        let patches = cells.len();

        let pixels = self.patch_pixels(&blocks.values, tokens);
        let pixels = Tensor::<2>::from_data(TensorData::new(pixels, [patches, 3 * patch * patch]), &self.device);
        let position = sampled(
            &self.position,
            v.posemb_grid_size,
            width,
            blocks.rows * merge,
            blocks.columns * merge,
            &cells,
        );
        let embedded = pixels.matmul(self.patch.clone())
            + Tensor::<2>::from_data(TensorData::new(position, [patches, width]), &self.device);
        let mut x = self.norm_in.apply(Tensor::cat(vec![self.class.clone(), embedded], 0));

        let (cos, sin) = rotary(&cells, head_dim, v.rope_theta());
        let shape = [patches + 1, 1, head_dim];
        let rope = Rope {
            cos: Tensor::from_data(TensorData::new(cos, shape), &self.device),
            sin: Tensor::from_data(TensorData::new(sin, shape), &self.device),
        };
        for layer in &self.layers {
            let attended = self.attention(layer, layer.norm_before.apply(x.clone()), &rope);
            x = x + layer.scale_before.clone().unsqueeze::<2>() * attended;
            let mlp = layer.down.apply(gelu(layer.up.apply(layer.norm_after.apply(x.clone()))));
            x = x + layer.scale_after.clone().unsqueeze::<2>() * mlp;
        }

        let merged = x.slice([1..patches + 1, 0..width]).reshape([tokens, merge * merge * width]);
        gelu(merged.matmul(self.merge_in.clone())).matmul(self.merge_out.clone())
    }

    fn attention(&self, layer: &Layer, x: Tensor<2>, rope: &Rope) -> Tensor<2> {
        let [positions, width] = x.dims();
        let heads = self.config.num_attention_heads;
        let head_dim = width / heads;
        let project = |linear: &Linear| linear.apply(x.clone()).reshape([positions, heads, head_dim]);
        let query = rope.apply(project(&layer.query)).swap_dims(0, 1);
        let key = rope.apply(project(&layer.key)).swap_dims(0, 1);
        let value = project(&layer.value).swap_dims(0, 1);
        let chunk = (self.score_bytes / (positions * size_of::<f32>())).clamp(1, positions);
        let scale = (head_dim as f64).powf(-0.5);

        let per_head = (0..heads)
            .map(|head| {
                let take = |t: &Tensor<3>| t.clone().slice([head..head + 1, 0..positions, 0..head_dim]);
                let (query, keys, values) = (take(&query), take(&key).swap_dims(1, 2), take(&value));
                let parts = (0..positions)
                    .step_by(chunk)
                    .map(|from| {
                        let to = (from + chunk).min(positions);
                        let scores = query.clone().slice([0..1, from..to, 0..head_dim]).matmul(keys.clone());
                        softmax(scores.mul_scalar(scale), 2).matmul(values.clone())
                    })
                    .collect();
                Tensor::cat(parts, 1)
            })
            .collect();
        layer.output.apply(Tensor::cat(per_head, 0).swap_dims(0, 1).reshape([positions, width]))
    }
}

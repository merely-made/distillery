// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The text decoder's weights other than the experts, read from a
//! [`Checkpoint`] into f32 tensors. A projection is held transposed
//! (`[in, out]`), so a row of tokens multiplies it from the left.

use burn::tensor::{Device, Tensor, TensorData};

use super::held::{Embedding, OrdinaryHold, Weight, f16_bytes};
use super::names::TEXT;
use super::config::TextConfig;
use super::{Checkpoint, bad_weights};
use crate::infer::InferError;

/// The most bytes one tensor may take in the file (the embedding of the
/// published model is 0.93 GB).
const TENSOR_LIMIT: usize = 2 << 30;

/// The convolution on a layer's keys or values.
pub(super) enum KeyValueConv {
    /// `[taps, channels]`, the last row weighting the current token.
    Fixed(Tensor<2>),
    /// Full-attention layers: `[taps, channels]` by reach, plus a projection
    /// of the layer input, `[hidden, heads * taps]`.
    Varying { fixed: Tensor<2>, project: Weight },
}

pub(super) struct Attention {
    pub sliding: bool,
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    /// Backward distances that carry a position bias.
    pub extent: usize,
    pub query: Weight,
    pub key: Weight,
    pub value: Weight,
    pub output: Weight,
    pub gate: Weight,
    pub sink: Weight,
    pub relative: Weight,
    /// `[1, heads, width]`.
    pub query_scale: Tensor<3>,
    /// `[1, heads, d_rel]`.
    pub relative_scale: Tensor<3>,
    /// `[d_rel, extent]`.
    pub relative_profiles: Tensor<2>,
    pub key_conv: KeyValueConv,
    pub value_conv: KeyValueConv,
}

/// The norms on the attention inputs: one shared, or one each.
pub(super) enum InputNorms {
    Shared(Tensor<1>),
    Each { query: Tensor<1>, key: Tensor<1>, value: Tensor<1> },
}

/// How a loop layer admits a message from the previous pass.
pub(super) struct MessageGate {
    /// `[2 * hidden, rank]`.
    pub down: Weight,
    /// `[rank, hidden]`.
    pub forget: Weight,
    pub gain: Weight,
}

pub(super) struct Layer {
    pub boundary: bool,
    /// The queries that build the attention input from saved layer inputs:
    /// `[1, hidden]`, or `[3, hidden]` in a full-attention layer. Layer 0 has
    /// none.
    pub attention_queries: Option<Tensor<2>>,
    pub mlp_query: Tensor<2>,
    pub input_norms: InputNorms,
    pub mlp_norm: Tensor<1>,
    pub attention: Attention,
    pub attention_conv: Tensor<2>,
    pub mlp_conv: Tensor<2>,
    /// `[hidden, experts]`.
    pub router: Weight,
    pub router_bias: Vec<f32>,
    /// Query, key, value and MLP gates, in a loop layer.
    pub gates: Option<[MessageGate; 4]>,
}

/// What the body keeps beside its layers: the embeddings.
pub(super) struct Weights {
    /// `[vocab, hidden]`, bf16 in host memory.
    pub embed: Embedding,
    pub embed_norm: Tensor<1>,
    /// `[hidden, unpadded vocab]`.
    pub unembed: Weight,
}

/// The weights of a run of layers `range` (all of them, or a stage's).
pub(super) struct Span {
    pub range: std::ops::Range<usize>,
    /// Layer `range.start` first.
    pub layers: Vec<Layer>,
    /// `[4, hidden]` per loop layer: query, key, value, MLP; empty when the
    /// loop is outside `range`.
    pub message_queries: Vec<Tensor<2>>,
    /// The output query and the final norm, when `range` ends the model.
    pub output: Option<(Tensor<2>, Tensor<1>)>,
}

struct Reader<'a> {
    checkpoint: &'a mut Checkpoint,
    device: &'a Device,
    hold: OrdinaryHold,
}

impl Reader<'_> {
    fn values(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), InferError> {
        let name = format!("{TEXT}{name}");
        let shape = self.checkpoint.shape(&name)?;
        Ok((shape, self.checkpoint.read_f32(&name, TENSOR_LIMIT)?))
    }

    fn vector(&mut self, name: &str) -> Result<Tensor<1>, InferError> {
        let (_, values) = self.values(name)?;
        let length = values.len();
        Ok(Tensor::from_data(TensorData::new(values, [length]), self.device))
    }

    /// A tensor as `[first dimension, the rest]`.
    fn matrix(&mut self, name: &str) -> Result<Tensor<2>, InferError> {
        let (shape, values) = self.values(name)?;
        let rows = if shape.len() == 1 { 1 } else { shape[0] };
        let columns = values.len() / rows.max(1);
        Ok(Tensor::from_data(TensorData::new(values, [rows, columns]), self.device))
    }

    /// A projection held `[in, out]`.
    fn weight(&mut self, name: &str) -> Result<Weight, InferError> {
        let (shape, values) = self.values(name)?;
        let rows = if shape.len() == 1 { 1 } else { shape[0] };
        let columns = values.len() / rows.max(1);
        Weight::new(values, rows, columns, self.hold, self.device)
    }

    fn transposed(&mut self, name: &str) -> Result<Tensor<2>, InferError> {
        Ok(self.matrix(name)?.swap_dims(0, 1))
    }
}

/// Rows read from the file at a time, to bound host memory.
const ROW_CHUNK: usize = 16_384;

impl Reader<'_> {
    /// The output embedding without its padding rows, `[hidden, vocab]`.
    fn unembed(&mut self, rows: usize, hidden: usize) -> Result<Weight, InferError> {
        let name = format!("{TEXT}unembed.weight");
        if self.hold == OrdinaryHold::F32 {
            let values = self.checkpoint.read_rows_f32(&name, 0, rows)?;
            return Weight::new(values, rows, hidden, self.hold, self.device);
        }
        // Converted a chunk at a time and uploaded once, as half floats.
        let mut bytes = Vec::with_capacity(rows * hidden * 2);
        for first in (0..rows).step_by(ROW_CHUNK) {
            let part = self.checkpoint.read_rows_f32(&name, first, ROW_CHUNK.min(rows - first))?;
            f16_bytes(&part, &mut bytes)?;
        }
        Weight::from_f16_bytes(bytes, rows, hidden, self.device)
    }

    /// The input embedding, all `rows` of it, kept as stored.
    fn embedding(&mut self, rows: usize, hidden: usize) -> Result<Embedding, InferError> {
        let name = format!("{TEXT}embed.weight");
        let mut values = Vec::with_capacity(rows * hidden);
        for first in (0..rows).step_by(ROW_CHUNK) {
            values.extend(self.checkpoint.read_bf16_rows(&name, first, ROW_CHUNK.min(rows - first))?);
        }
        Ok(Embedding { rows: values, hidden })
    }
}

impl Reader<'_> {
    fn layer(&mut self, config: &TextConfig, layer: usize) -> Result<Layer, InferError> {
        let r = self;
        let p = format!("layers.{layer}.");
        let sliding = config.is_sliding(layer);
        let (heads, kv_heads, width, extent) = config.attention_shape(layer);
        let key_value_conv = |r: &mut Reader, side: &str| -> Result<KeyValueConv, InferError> {
            if sliding {
                // Stored `[channels, 1, taps]`.
                return Ok(KeyValueConv::Fixed(r.transposed(&format!("{p}attn.{side}_sconv.weight"))?));
            }
            Ok(KeyValueConv::Varying {
                fixed: r.matrix(&format!("{p}attn.{side}_sconv.static_w"))?,
                project: r.weight(&format!("{p}attn.{side}_sconv.weight_proj"))?,
            })
        };
        let attention = Attention {
            sliding,
            heads,
            kv_heads,
            width,
            extent,
            key_conv: key_value_conv(r, "k")?,
            value_conv: key_value_conv(r, "v")?,
            query: r.weight(&format!("{p}attn.wq_du.weight"))?,
            key: r.weight(&format!("{p}attn.wk_dv.weight"))?,
            value: r.weight(&format!("{p}attn.wv_dv.weight"))?,
            output: r.weight(&format!("{p}attn.wo_ud.weight"))?,
            gate: r.weight(&format!("{p}attn.gate_attn.weight"))?,
            sink: r.weight(&format!("{p}attn.attn_sink_proj.weight"))?,
            relative: r.weight(&format!("{p}attn.wr_du.weight"))?,
            query_scale: r.matrix(&format!("{p}attn.q_l2_clip.scale"))?.unsqueeze::<3>(),
            relative_scale: r.matrix(&format!("{p}attn.rel_l2_clip.scale"))?.unsqueeze::<3>(),
            relative_profiles: r.matrix(&format!("{p}attn.rel_logits_proj.proj"))?,
        };
        let input_norms = if sliding {
            InputNorms::Shared(r.vector(&format!("{p}attn_norm.weight"))?)
        } else {
            InputNorms::Each {
                query: r.vector(&format!("{p}q_input_norm.weight"))?,
                key: r.vector(&format!("{p}k_input_norm.weight"))?,
                value: r.vector(&format!("{p}v_input_norm.weight"))?,
            }
        };
        let gates = if config.is_loop(layer) {
            let mut gate = |name: &str| -> Result<MessageGate, InferError> {
                Ok(MessageGate {
                    down: r.weight(&format!("{p}controllers.{name}.down_weight"))?,
                    forget: r.weight(&format!("{p}controllers.{name}.forget_weight"))?,
                    gain: r.weight(&format!("{p}controllers.{name}.gain_weight"))?,
                })
            };
            Some([gate("attn")?, gate("k")?, gate("v")?, gate("mlp")?])
        } else {
            None
        };
        let (_, router_bias) = r.values(&format!("{p}mlp.gate.bias"))?;
        Ok(Layer {
            boundary: config.is_block_boundary(layer),
            // Query `i` in the file belongs to layer `i + 1`.
            attention_queries: match layer {
                0 => None,
                _ => Some(r.matrix(&format!("attn_res.attn_queries.{}", layer - 1))?),
            },
            mlp_query: r.matrix(&format!("attn_res.mlp_queries.{layer}"))?,
            input_norms,
            mlp_norm: r.vector(&format!("{p}mlp_norm.weight"))?,
            attention,
            attention_conv: r.transposed(&format!("{p}attn_sconv.weight"))?,
            mlp_conv: r.transposed(&format!("{p}mlp_sconv.weight"))?,
            router: r.weight(&format!("{p}mlp.gate.weight"))?,
            router_bias,
            gates,
        })
    }

    /// The file holds each loop layer's query and MLP queries in one tensor
    /// and its key and value queries in another.
    fn message_queries(&mut self, config: &TextConfig) -> Result<Vec<Tensor<2>>, InferError> {
        let hidden = config.hidden_size;
        let (_, outer) = self.values("middle_cycle_cross_pass_queries")?;
        let (_, inner) = self.values("middle_cycle_cross_pass_kv_queries")?;
        Ok((0..config.loop_layers())
            .map(|layer| {
                let pair = |values: &[f32], index: usize| {
                    values[(2 * layer + index) * hidden..(2 * layer + index + 1) * hidden].to_vec()
                };
                let rows = [pair(&outer, 0), pair(&inner, 0), pair(&inner, 1), pair(&outer, 1)].concat();
                Tensor::from_data(TensorData::new(rows, [4, hidden]), self.device)
            })
            .collect())
    }
}

fn check_taps(config: &TextConfig) -> Result<(), InferError> {
    if config.sconv_kernel_size < 2 {
        return Err(bad_weights("sconv_kernel_size below 2"));
    }
    Ok(())
}

impl Weights {
    pub(super) fn read(checkpoint: &mut Checkpoint, device: &Device, hold: OrdinaryHold) -> Result<Self, InferError> {
        let config = checkpoint.config().text_config.clone();
        check_taps(&config)?;
        let mut r = Reader { checkpoint, device, hold };
        let unembed = r.unembed(config.unpadded_vocab_size, config.hidden_size)?;
        let embed = r.embedding(config.vocab_size, config.hidden_size)?;
        Ok(Self { embed, embed_norm: r.vector("embed_norm.weight")?, unembed })
    }
}

impl Span {
    /// Layers `range`, with the loop's message queries when the loop is in
    /// it and the output weights when it ends the model.
    pub(super) fn read(
        checkpoint: &mut Checkpoint,
        device: &Device,
        hold: OrdinaryHold,
        range: std::ops::Range<usize>,
    ) -> Result<Self, InferError> {
        let config = checkpoint.config().text_config.clone();
        check_taps(&config)?;
        let mut r = Reader { checkpoint, device, hold };
        let layers = range.clone().map(|layer| r.layer(&config, layer)).collect::<Result<_, _>>()?;
        let looped = range.contains(&config.loop_config.core_start);
        let message_queries = if looped { r.message_queries(&config)? } else { Vec::new() };
        let output = match range.end == config.num_hidden_layers {
            true => Some((r.matrix("attn_res.output_query")?, r.vector("norm.weight")?)),
            false => None,
        };
        Ok(Self { range, layers, message_queries, output })
    }

    pub(super) fn layer(&self, index: usize) -> &Layer {
        &self.layers[index - self.range.start]
    }
}

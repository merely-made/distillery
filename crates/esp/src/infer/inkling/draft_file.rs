// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! `mtp.safetensors`, the prediction head's own file beside the checkpoint
//! (not in its index). Its header is compared whole with the table the config
//! implies, so an extra, missing, mistyped or misshapen tensor is refused by
//! name; tensors are then read by byte range. Names and types are those
//! vLLM's `Inkling2DSparkModel.load_weights` takes (all bf16).

use std::collections::BTreeMap;

use safetensors::tensor::Dtype;

use super::InklingConfig;
use super::bad_weights;
use super::draft_config::DraftConfig;
use super::source::{TensorSource, Tensors};
use crate::infer::InferError;

pub(super) const FILE: &str = "mtp.safetensors";

/// Every tensor the file must hold, with its shape; all are bf16.
pub(super) fn expected(draft: &DraftConfig, padded_vocab: usize) -> BTreeMap<String, Vec<usize>> {
    let (h, d, rank) = (draft.hidden_size, draft.head_dim, draft.markov_rank);
    let (q, kv, inner) = (draft.num_attention_heads * d, draft.num_key_value_heads * d, draft.intermediate_size);
    let mut table = BTreeMap::new();
    let mut put = |name: String, shape: &[usize]| {
        table.insert(name, shape.to_vec());
    };
    put("fuse_weight".into(), &[draft.num_hidden_layers + 1, draft.target_layer_ids.len()]);
    put("mask_embed".into(), &[h]);
    put("norm.weight".into(), &[h]);
    for layer in 0..draft.num_hidden_layers {
        let p = format!("layers.{layer}.");
        for norm in ["dflare_norm", "input_layernorm", "post_attention_layernorm"] {
            put(format!("{p}{norm}.weight"), &[h]);
        }
        put(format!("{p}mlp.gate_proj.weight"), &[inner, h]);
        put(format!("{p}mlp.up_proj.weight"), &[inner, h]);
        put(format!("{p}mlp.down_proj.weight"), &[h, inner]);
        for norm in ["q_norm", "k_norm", "k_norm_ctx"] {
            put(format!("{p}self_attn.{norm}.weight"), &[d]);
        }
        put(format!("{p}self_attn.q_proj.weight"), &[q, h]);
        for projection in ["k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"] {
            put(format!("{p}self_attn.{projection}.weight"), &[kv, h]);
        }
        put(format!("{p}self_attn.o_proj.weight"), &[h, q]);
    }
    let m = "markov_head.";
    put(format!("{m}dflare_norm.weight"), &[h]);
    put(format!("{m}hidden_out.weight"), &[h, rank]);
    put(format!("{m}hidden_out.bias"), &[h]);
    put(format!("{m}markov_w1.weight"), &[padded_vocab, rank]);
    put(format!("{m}rnn_proj.weight"), &[3 * rank, 2 * rank + 2 * h]);
    put(format!("{m}rnn_proj.bias"), &[3 * rank]);
    table
}

pub(super) struct DraftFile {
    source: Box<dyn TensorSource>,
    tensors: Tensors,
}

impl DraftFile {
    /// The head's tensors from any source, checked against `config`.
    pub(super) fn from_source(
        source: Box<dyn TensorSource>,
        tensors: Tensors,
        config: &InklingConfig,
    ) -> Result<Self, InferError> {
        let draft = config
            .mtp_config
            .as_ref()
            .ok_or_else(|| bad_weights("drafting is on but config.json has no mtp_config"))?;
        let table = expected(draft, config.text_config.vocab_size);
        if let Some(name) = tensors.keys().find(|name| !table.contains_key(*name)) {
            return Err(bad_weights(format!("{FILE}: unexpected tensor {name}")));
        }
        for (name, shape) in &table {
            let info = tensors.get(name).ok_or_else(|| bad_weights(format!("{FILE}: missing tensor {name}")))?;
            if info.dtype != Dtype::BF16 || info.shape != *shape {
                return Err(bad_weights(format!(
                    "{FILE}: {name} is {:?} {:?}, expected BF16 {shape:?}",
                    info.dtype, info.shape
                )));
            }
        }
        Ok(Self { source, tensors })
    }

    /// Every tensor's name and table entry.
    pub(super) fn tensors(&self) -> &Tensors {
        &self.tensors
    }

    /// Bytes `range` of a tensor as stored, into `out`.
    pub(super) fn read_into(&mut self, name: &str, range: std::ops::Range<usize>, out: &mut [u8]) -> Result<(), InferError> {
        let info = self.tensors.get(name).ok_or_else(|| bad_weights(format!("{FILE}: no tensor {name}")))?.clone();
        let (start, end) = info.data_offsets;
        if range.end > end - start || range.len() != out.len() {
            return Err(bad_weights(format!("{FILE}: range outside {name}")));
        }
        self.source.read_into(name, &info, range, out)
    }

    /// A tensor as stored.
    pub(super) fn bf16(&mut self, name: &str) -> Result<Vec<half::bf16>, InferError> {
        let info = self.tensors.get(name).ok_or_else(|| bad_weights(format!("{FILE}: no tensor {name}")))?;
        let (start, end) = info.data_offsets;
        let mut bytes = vec![0; end - start];
        self.read_into(name, 0..end - start, &mut bytes)?;
        let values: Vec<half::bf16> = bytes.as_chunks::<2>().0.iter().map(|b| half::bf16::from_le_bytes(*b)).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(bad_weights(format!("{FILE}: non-finite value in {name}")));
        }
        Ok(values)
    }

    /// A tensor widened to f32.
    pub(super) fn f32(&mut self, name: &str) -> Result<Vec<f32>, InferError> {
        Ok(self.bf16(name)?.iter().map(|v| v.to_f32()).collect())
    }

    /// A matrix widened to f32, with its rows and columns as stored.
    pub(super) fn matrix(&mut self, name: &str) -> Result<(usize, usize, Vec<f32>), InferError> {
        let shape = self.tensors.get(name).map(|info| info.shape.clone()).unwrap_or_default();
        let [rows, columns] = shape[..] else {
            return Err(bad_weights(format!("{FILE}: {name} is not a matrix")));
        };
        Ok((rows, columns, self.f32(name)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::inkling::config::tests::REAL;

    #[test]
    fn the_published_head_holds_fifty_four_tensors() {
        let config = InklingConfig::from_json_bytes(REAL).unwrap();
        let table = expected(config.mtp_config.as_ref().unwrap(), config.text_config.vocab_size);
        assert_eq!(table.len(), 54);
        assert_eq!(table["markov_head.markov_w1.weight"], [201024, 256]);
        assert_eq!(table["markov_head.rnn_proj.weight"], [768, 5120]);
        assert_eq!(table["layers.2.self_attn.k_proj_ctx.weight"], [1024, 2304]);
        assert_eq!(table["fuse_weight"], [4, 4]);
    }
}

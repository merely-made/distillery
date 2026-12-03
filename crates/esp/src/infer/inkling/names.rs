// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Every tensor the checkpoint must hold, by its name in the file, with its
//! type and shape, derived from the config. The checkpoint is compared with
//! this table whole, so a tensor outside it is refused by name.

use std::collections::BTreeMap;

use safetensors::tensor::Dtype;

use super::InklingConfig;

/// How a layer's expert weights are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertFormat {
    /// 4-bit codes, an e4m3 scale per 16 and a factor per expert.
    Nvfp4,
    /// e4m3 values and a power-of-two scale per 32.
    Mxfp8,
    /// Plain floats, as the reference writes a model it built itself.
    Float(FloatType),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatType {
    F32,
    Bf16,
}

impl ExpertFormat {
    /// From the type of the layer's `w13_weight`.
    pub(super) fn of(dtype: Dtype) -> Option<Self> {
        match dtype {
            Dtype::U8 => Some(Self::Nvfp4),
            Dtype::F8_E4M3 => Some(Self::Mxfp8),
            Dtype::F32 => Some(Self::Float(FloatType::F32)),
            Dtype::BF16 => Some(Self::Float(FloatType::Bf16)),
            _ => None,
        }
    }
}

pub(super) type Table = BTreeMap<String, (Dtype, Vec<usize>)>;

pub(super) const TEXT: &str = "model.llm.";
pub(super) const VISION: &str = "model.visual.";

/// The table, given each layer's expert format.
pub(super) fn expected(config: &InklingConfig, formats: &[ExpertFormat]) -> Table {
    let mut table = Table::new();
    let t = &config.text_config;
    let (h, kernel) = (t.hidden_size, t.sconv_kernel_size);
    let mut bf16 = |name: String, shape: &[usize]| {
        table.insert(name, (Dtype::BF16, shape.to_vec()));
    };

    for name in ["embed.weight", "unembed.weight"] {
        bf16(format!("{TEXT}{name}"), &[t.vocab_size, h]);
    }
    for name in ["embed_norm.weight", "norm.weight"] {
        bf16(format!("{TEXT}{name}"), &[h]);
    }
    for layer in 0..t.num_hidden_layers {
        let p = format!("{TEXT}layers.{layer}.");
        let (heads, kv_heads, width, extent) = t.attention_shape(layer);
        let (q, kv) = (heads * width, kv_heads * width);
        bf16(format!("{p}attn.wq_du.weight"), &[q, h]);
        bf16(format!("{p}attn.wk_dv.weight"), &[kv, h]);
        bf16(format!("{p}attn.wv_dv.weight"), &[kv, h]);
        bf16(format!("{p}attn.wo_ud.weight"), &[h, q]);
        bf16(format!("{p}attn.gate_attn.weight"), &[q, h]);
        bf16(format!("{p}attn.attn_sink_proj.weight"), &[heads, h]);
        bf16(format!("{p}attn.wr_du.weight"), &[heads * t.d_rel, h]);
        bf16(format!("{p}attn.q_l2_clip.scale"), &[heads, width]);
        bf16(format!("{p}attn.rel_l2_clip.scale"), &[heads, t.d_rel]);
        bf16(format!("{p}attn.rel_logits_proj.proj"), &[t.d_rel, extent]);
        for side in ["k", "v"] {
            if t.is_sliding(layer) {
                bf16(format!("{p}attn.{side}_sconv.weight"), &[kv, 1, kernel]);
            } else {
                bf16(format!("{p}attn.{side}_sconv.static_w"), &[kernel, kv]);
                bf16(format!("{p}attn.{side}_sconv.weight_proj"), &[kv_heads * kernel, h]);
            }
        }
        if t.is_sliding(layer) {
            bf16(format!("{p}attn_norm.weight"), &[h]);
        } else {
            for side in ["q", "k", "v"] {
                bf16(format!("{p}{side}_input_norm.weight"), &[h]);
            }
        }
        bf16(format!("{p}mlp_norm.weight"), &[h]);
        bf16(format!("{p}attn_sconv.weight"), &[h, 1, kernel]);
        bf16(format!("{p}mlp_sconv.weight"), &[h, 1, kernel]);
        bf16(format!("{p}mlp.gate.weight"), &[t.n_routed_experts, h]);
        if t.is_loop(layer) {
            let rank = t.loop_config.gate_rank;
            for gate in ["attn", "k", "v", "mlp"] {
                bf16(format!("{p}controllers.{gate}.down_weight"), &[rank, 2 * h]);
                bf16(format!("{p}controllers.{gate}.forget_weight"), &[h, rank]);
                bf16(format!("{p}controllers.{gate}.gain_weight"), &[h, rank]);
            }
        }
    }

    let v = &config.vision_config;
    let (w, mlp) = (v.hidden_size, (v.hidden_size as f64 * v.mlp_ratio) as usize);
    let merged = w * v.adapter_merge_size * v.adapter_merge_size;
    let pixels = 3 * v.native_patch_size * v.native_patch_size;
    let e = format!("{VISION}backbone.embeddings.");
    bf16(format!("{e}class_embedding"), &[w]);
    bf16(format!("{e}cls_position_embedding"), &[w]);
    bf16(format!("{e}patch_embedding.weight"), &[w, pixels]);
    bf16(format!("{e}position_embedding"), &[v.posemb_grid_size * v.posemb_grid_size, w]);
    for part in ["weight", "bias"] {
        bf16(format!("{VISION}backbone.ln_pre.{part}"), &[w]);
    }
    bf16(format!("{VISION}proj_in.weight"), &[v.projection_hidden_dim, merged]);
    bf16(format!("{VISION}proj_out.weight"), &[v.text_hidden_size, v.projection_hidden_dim]);
    for layer in 0..v.num_hidden_layers {
        let p = format!("{VISION}backbone.layers.{layer}.");
        for norm in ["ln_1", "ln_2"] {
            bf16(format!("{p}{norm}.weight"), &[w]);
            bf16(format!("{p}{norm}.bias"), &[w]);
        }
        for scale in ["ls_1", "ls_2"] {
            bf16(format!("{p}{scale}.gamma"), &[w]);
        }
        bf16(format!("{p}mlp.c_fc.weight"), &[mlp, w]);
        bf16(format!("{p}mlp.c_fc.bias"), &[mlp]);
        bf16(format!("{p}mlp.c_proj.weight"), &[w, mlp]);
        bf16(format!("{p}mlp.c_proj.bias"), &[w]);
        for projection in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            bf16(format!("{p}self_attn.{projection}.weight"), &[w, w]);
            bf16(format!("{p}self_attn.{projection}.bias"), &[w]);
        }
    }

    let mut f32 = |name: String, shape: &[usize]| {
        table.insert(name, (Dtype::F32, shape.to_vec()));
    };
    // Query i builds the attention input of layer i + 1; a full-attention
    // layer takes three (query, key, value).
    for query in 0..t.num_hidden_layers - 1 {
        let shape: &[usize] = if t.is_sliding(query + 1) { &[h] } else { &[3, h] };
        f32(format!("{TEXT}attn_res.attn_queries.{query}"), shape);
    }
    for layer in 0..t.num_hidden_layers {
        f32(format!("{TEXT}attn_res.mlp_queries.{layer}"), &[h]);
        f32(format!("{TEXT}layers.{layer}.mlp.gate.bias"), &[t.n_routed_experts]);
    }
    f32(format!("{TEXT}attn_res.output_query"), &[h]);
    for name in ["middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"] {
        f32(format!("{TEXT}{name}"), &[2 * t.loop_layers(), h]);
    }

    let (n, i) = (t.n_routed_experts, t.intermediate_size);
    for (layer, format) in formats.iter().enumerate() {
        let p = format!("{TEXT}layers.{layer}.mlp.experts.");
        // (name, rows, columns): gate and up stacked, then down.
        for (name, rows, columns) in [("w13_weight", 2 * i, h), ("w2_weight", h, i)] {
            let mut put = |suffix: &str, dtype, shape: &[usize]| {
                table.insert(format!("{p}{name}{suffix}"), (dtype, shape.to_vec()));
            };
            match format {
                ExpertFormat::Nvfp4 => {
                    put("", Dtype::U8, &[n, rows, columns / 2]);
                    put("_scale", Dtype::F8_E4M3, &[n, rows, columns / super::quant::NVFP4_BLOCK]);
                    put("_amax", Dtype::F32, &[n]);
                    put("_outer_scale_denominator", Dtype::F32, &[1]);
                }
                ExpertFormat::Mxfp8 => {
                    put("", Dtype::F8_E4M3, &[n, rows, columns]);
                    put("_scale", Dtype::U8, &[n, rows, columns / super::quant::MXFP8_BLOCK]);
                }
                ExpertFormat::Float(FloatType::F32) => put("", Dtype::F32, &[n, rows, columns]),
                ExpertFormat::Float(FloatType::Bf16) => put("", Dtype::BF16, &[n, rows, columns]),
            }
        }
    }
    table
}

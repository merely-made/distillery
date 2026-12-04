// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The nested `config.json`. A field this crate does not know is refused by
//! name, as is a value that selects a computation it does not implement.

use serde::{Deserialize, Serialize};

use super::bad_config;
use super::draft_config::DraftConfig;
use crate::infer::InferError;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InklingConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub dtype: String,
    pub eos_token_id: u32,
    /// The id whose positions take image rows. Optional in the file; the
    /// reference library's default is [`DEFAULT_IMAGE_TOKEN_ID`]. A model whose
    /// vocabulary is smaller (the tiny fixture) simply has no image prompts.
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
    /// The prediction head's config; a checkpoint without one opens with
    /// drafting off.
    #[serde(default)]
    pub mtp_config: Option<DraftConfig>,
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TextConfig {
    pub model_type: String,
    pub model_max_length: usize,
    pub torch_dtype: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub swa_head_dim: usize,
    pub sliding_window_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub q_bias: bool,
    pub o_bias: bool,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f64,
    pub rms_norm_eps: f64,
    pub use_value_norm_no_gamma: bool,
    pub qk_l2_clip_threshold: f64,
    pub rel_l2_clip_threshold: f64,
    pub sconv_kernel_size: usize,
    pub final_logit_softcapping: f64,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f64,
    pub mlp_up_softcap: f64,
    pub route_scale: f64,
    pub use_gate_bias: bool,
    pub loop_config: LoopConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisionConfig {
    pub model_type: String,
    pub text_hidden_size: usize,
    pub temporal_patch_size: usize,
    pub native_patch_size: usize,
    pub adapter_merge_size: usize,
    pub projection_hidden_dim: usize,
    pub projector_bias: bool,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: f64,
    pub posemb_grid_size: usize,
    pub layer_norm_eps: f64,
    /// The reference's `rope_parameters`; the base is optional.
    #[serde(default)]
    pub rope_parameters: Option<RopeParameters>,
    /// Optional; only exact GELU is implemented.
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    /// The layer scales' start value in a fresh model. Optional; the weights
    /// carry the trained scales, so it does not change a forward pass.
    #[serde(default = "default_layer_scale_init_value")]
    pub layer_scale_init_value: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

/// The reference library's defaults for what a config may leave out.
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 200054;
const DEFAULT_ROPE_THETA: f64 = 10000.0;

fn default_image_token_id() -> u32 {
    DEFAULT_IMAGE_TOKEN_ID
}
fn default_rope_theta() -> f64 {
    DEFAULT_ROPE_THETA
}
fn default_rope_type() -> String {
    "axial".into()
}
fn default_hidden_act() -> String {
    "gelu".into()
}
fn default_layer_scale_init_value() -> f64 {
    0.1
}

impl VisionConfig {
    /// Pixels on a side of the square one image token covers.
    pub fn block_size(&self) -> usize {
        self.native_patch_size * self.adapter_merge_size
    }

    /// The base of the axial rotary frequencies.
    pub fn rope_theta(&self) -> f64 {
        self.rope_parameters.as_ref().map_or(DEFAULT_ROPE_THETA, |rope| rope.rope_theta)
    }
}

fn require(holds: bool, field: &str, detail: &str) -> Result<(), InferError> {
    if holds {
        return Ok(());
    }
    Err(InferError::Unsupported {
        feature: format!("inkling {field}"),
        detail: detail.into(),
    })
}

impl InklingConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, InferError> {
        let config: Self = serde_json::from_slice(bytes).map_err(bad_config)?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), InferError> {
        let (t, v) = (&self.text_config, &self.vision_config);
        require(self.model_type == "inkling2_loop", "model_type", &self.model_type)?;
        require(t.model_type == "inkling2_loop_text", "text model_type", &t.model_type)?;
        require(v.model_type == "inkling2_vision", "vision model_type", &v.model_type)?;
        // Each of these selects a path the reference does not have or this
        // crate has not read.
        require(!t.q_bias && !t.o_bias, "q_bias/o_bias", "projection biases")?;
        require(t.use_value_norm_no_gamma, "use_value_norm_no_gamma", "false")?;
        require(t.attn_res_normalize_values, "attn_res_normalize_values", "false")?;
        require(t.n_shared_experts == 0, "n_shared_experts", "shared experts")?;
        require(t.use_gate_bias, "use_gate_bias", "false")?;
        require(!t.loop_config.is_varloop, "loop_config.is_varloop", "variable loop")?;
        require(!v.projector_bias, "vision projector_bias", "true")?;
        require(v.hidden_act == "gelu", "vision hidden_act", &v.hidden_act)?;
        if let Some(rope) = &v.rope_parameters {
            require(rope.rope_type == "axial", "vision rope_type", &rope.rope_type)?;
        }
        if !(v.rope_theta().is_finite() && v.rope_theta() > 1.0) {
            return Err(bad_config("vision rope_theta must be finite and above 1"));
        }

        let block = t.n_layers_per_attn_res_block;
        let l = &t.loop_config;
        let sane = block > 0
            && t.num_hidden_layers > 0
            && l.num_passes >= 1
            && l.core_start > 0
            && l.core_start < l.core_end
            && l.core_end <= t.num_hidden_layers
            && l.core_start % block == 0
            && l.core_end % block == 0
            && l.gate_rank > 0;
        if !sane {
            return Err(bad_config("loop bounds must be block multiples inside the layers"));
        }
        let positive = [
            t.hidden_size,
            t.head_dim,
            t.swa_head_dim,
            t.num_key_value_heads,
            t.swa_num_key_value_heads,
            t.d_rel,
            t.rel_extent,
            t.sliding_window_size,
            t.sconv_kernel_size,
            t.n_routed_experts,
            t.num_experts_per_tok,
            t.intermediate_size,
            v.hidden_size,
            v.num_attention_heads,
            v.native_patch_size,
            v.adapter_merge_size,
            v.posemb_grid_size,
        ];
        if positive.contains(&0) {
            return Err(bad_config("a size is zero"));
        }
        // The rotary angles need a head width that is a multiple of four.
        if v.hidden_size % v.num_attention_heads != 0 || (v.hidden_size / v.num_attention_heads) % 4 != 0 {
            return Err(bad_config("vision head width must be a multiple of four"));
        }
        if t.num_attention_heads % t.num_key_value_heads != 0
            || t.swa_num_attention_heads % t.swa_num_key_value_heads != 0
        {
            return Err(bad_config("query heads must be a multiple of key-value heads"));
        }
        if t.num_experts_per_tok > t.n_routed_experts {
            return Err(bad_config("more experts per token than experts"));
        }
        if t.unpadded_vocab_size > t.vocab_size || t.unpadded_vocab_size == 0 {
            return Err(bad_config("unpadded_vocab_size outside the vocabulary"));
        }
        if self.eos_token_id as usize >= t.unpadded_vocab_size {
            return Err(bad_config("eos_token_id outside the vocabulary"));
        }
        if v.text_hidden_size != t.hidden_size {
            return Err(bad_config("vision text_hidden_size differs from hidden_size"));
        }
        let mut local = t.local_layer_ids.clone();
        local.sort_unstable();
        local.dedup();
        if local.len() != t.local_layer_ids.len() || local.last().is_some_and(|&i| i >= t.num_hidden_layers) {
            return Err(bad_config("local_layer_ids repeats or names a layer that does not exist"));
        }
        if let Some(draft) = &self.mtp_config {
            draft.validate(t)?;
        }
        Ok(())
    }
}

impl TextConfig {
    /// A sliding-window layer; the others attend over the whole context.
    pub fn is_sliding(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }

    /// One of the layers run `num_passes` times.
    pub fn is_loop(&self, layer: usize) -> bool {
        (self.loop_config.core_start..self.loop_config.core_end).contains(&layer)
    }

    /// A layer whose input joins the block states instead of being added back.
    pub fn is_block_boundary(&self, layer: usize) -> bool {
        layer % self.n_layers_per_attn_res_block == 0
    }

    pub fn loop_layers(&self) -> usize {
        self.loop_config.core_end - self.loop_config.core_start
    }

    /// Layer applications per token, and so cache slots per session.
    pub fn layer_applications(&self) -> usize {
        self.num_hidden_layers + (self.loop_config.num_passes - 1) * self.loop_layers()
    }

    /// (query heads, key-value heads, head width, position-bias extent).
    pub fn attention_shape(&self, layer: usize) -> (usize, usize, usize, usize) {
        if self.is_sliding(layer) {
            (
                self.swa_num_attention_heads,
                self.swa_num_key_value_heads,
                self.swa_head_dim,
                self.sliding_window_size,
            )
        } else {
            (self.num_attention_heads, self.num_key_value_heads, self.head_dim, self.rel_extent)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const REAL: &[u8] = include_bytes!("../../../tests/fixtures/inkling2_mini_config.json");

    #[test]
    fn the_published_config_parses_to_the_published_shape() {
        let config = InklingConfig::from_json_bytes(REAL).unwrap();
        let t = &config.text_config;
        assert_eq!((t.hidden_size, t.num_hidden_layers, t.n_routed_experts), (2304, 24, 128));
        assert_eq!(t.layer_applications(), 48);
        let full: Vec<_> = (0..24).filter(|&i| !t.is_sliding(i)).collect();
        assert_eq!(full, [5, 11, 17, 23]);
        let boundaries: Vec<_> = (0..24).filter(|&i| t.is_block_boundary(i)).collect();
        assert_eq!(boundaries, [0, 6, 12, 18]);
        assert_eq!((6..18).filter(|&i| t.is_loop(i)).count(), 12);
        assert!(!t.is_loop(5) && !t.is_loop(18));
        assert_eq!(t.attention_shape(0), (24, 8, 128, 1024));
    }

    fn edited(edit: impl FnOnce(&mut serde_json::Value)) -> String {
        let mut value: serde_json::Value = serde_json::from_slice(REAL).unwrap();
        edit(&mut value);
        match InklingConfig::from_json_bytes(&serde_json::to_vec(&value).unwrap()) {
            Ok(_) => panic!("accepted"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn unknown_fields_and_unread_paths_are_refused_by_name() {
        assert!(edited(|c| c["text_config"]["rope_theta"] = 1.0.into()).contains("rope_theta"));
        assert!(edited(|c| c["surprise"] = 1.into()).contains("surprise"));
        assert!(edited(|c| c["model_type"] = "inkling2".into()).contains("model_type"));
        assert!(edited(|c| c["text_config"]["n_shared_experts"] = 1.into()).contains("n_shared_experts"));
        assert!(edited(|c| c["text_config"]["loop_config"]["is_varloop"] = true.into()).contains("is_varloop"));
        assert!(edited(|c| c["text_config"]["loop_config"]["core_start"] = 5.into()).contains("loop bounds"));
        assert!(edited(|c| c["text_config"]["loop_config"]["core_end"] = 30.into()).contains("loop bounds"));
        assert!(edited(|c| c["text_config"]["local_layer_ids"] = vec![0, 0].into()).contains("local_layer_ids"));
        assert!(edited(|c| c["text_config"]["hidden_size"] = 0.into()).contains("zero"));
    }

    #[test]
    fn optional_vision_fields_default_to_the_reference_and_other_values_are_checked() {
        let config = InklingConfig::from_json_bytes(REAL).unwrap();
        let v = &config.vision_config;
        assert_eq!((config.image_token_id, v.rope_theta(), v.hidden_act.as_str()), (200054, 10000.0, "gelu"));
        assert_eq!((v.layer_scale_init_value, v.block_size()), (0.1, 40));
        let mut value: serde_json::Value = serde_json::from_slice(REAL).unwrap();
        value["image_token_id"] = 7.into();
        value["vision_config"]["rope_parameters"] = serde_json::json!({ "rope_theta": 500.0 });
        let config = InklingConfig::from_json_bytes(&serde_json::to_vec(&value).unwrap()).unwrap();
        assert_eq!((config.image_token_id, config.vision_config.rope_theta()), (7, 500.0));
        assert!(edited(|c| c["vision_config"]["hidden_act"] = "gelu_new".into()).contains("hidden_act"));
        let default_rope = serde_json::json!({ "rope_type": "default" });
        assert!(edited(|c| c["vision_config"]["rope_parameters"] = default_rope).contains("rope_type"));
    }
}

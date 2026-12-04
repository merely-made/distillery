// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The prediction head's `mtp_config`. What vLLM's
//! `Inkling2DSparkConfig.from_target` refuses is refused here, and so is any
//! key this crate does not know (vLLM `vllm/models/inkling2/configs.py` at
//! commit `eca2dfec`, Apache-2.0).

use serde::{Deserialize, Serialize};

use super::config::TextConfig;
use super::bad_config;
use crate::infer::InferError;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DraftConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    /// The anchor and the masks after it; one pass drafts `block_size - 1`
    /// tokens. vLLM's default when absent.
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    pub markov_rank: usize,
    pub markov_head_type: String,
    /// Main-model layer visits (loop passes counted) whose running block state
    /// is read, then the number of visits, which stands for the final-norm
    /// output.
    pub target_layer_ids: Vec<usize>,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
    /// Dropped by vLLM; kept here only so the file parses.
    #[serde(default)]
    pub torch_dtype: Option<String>,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub architectures: Option<Vec<String>>,
}

fn default_block_size() -> usize {
    8
}

impl DraftConfig {
    /// Whether draft layer `layer` sees only a window of the context.
    pub fn is_local(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }

    /// Tokens one pass drafts.
    pub fn drafted(&self) -> usize {
        self.block_size - 1
    }

    /// The main-model visits captured before they run (all but the last id).
    pub fn captured_visits(&self) -> &[usize] {
        &self.target_layer_ids[..self.target_layer_ids.len() - 1]
    }

    pub(super) fn validate(&self, text: &TextConfig) -> Result<(), InferError> {
        let ids = &self.target_layer_ids;
        let increasing = ids.windows(2).all(|pair| pair[0] < pair[1]);
        if ids.len() < 2 || !increasing || ids.last() != Some(&text.layer_applications()) {
            return Err(bad_config(
                "mtp_config target_layer_ids must be increasing layer visits followed by the number of visits",
            ));
        }
        if self.hidden_size != text.hidden_size {
            return Err(bad_config("mtp_config hidden_size differs from the text model's"));
        }
        if self.markov_head_type != "rnn_hidden" {
            return Err(InferError::Unsupported {
                feature: "inkling mtp_config markov_head_type".into(),
                detail: self.markov_head_type.clone(),
            });
        }
        if self.q_bias || self.o_bias {
            return Err(InferError::Unsupported {
                feature: "inkling mtp_config q_bias/o_bias".into(),
                detail: "projection biases".into(),
            });
        }
        let sizes = [
            self.num_hidden_layers,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.intermediate_size,
            self.sliding_window_size,
            self.markov_rank,
        ];
        if sizes.contains(&0) {
            return Err(bad_config("mtp_config: a size is zero"));
        }
        if self.block_size < 2 {
            return Err(bad_config("mtp_config block_size must be at least 2"));
        }
        if !self.num_attention_heads.is_multiple_of(self.num_key_value_heads) || !self.head_dim.is_multiple_of(2) {
            return Err(bad_config("mtp_config heads must group evenly and head_dim must be even"));
        }
        if self.local_layer_ids.iter().any(|&layer| layer >= self.num_hidden_layers) {
            return Err(bad_config("mtp_config local_layer_ids names a layer that does not exist"));
        }
        // vLLM refuses to serve a context longer than the head's positions.
        if text.model_max_length > self.max_position_embeddings {
            return Err(bad_config("mtp_config max_position_embeddings is below the text model's context"));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 1.0) {
            return Err(bad_config("mtp_config rope_theta must be finite and above 1"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::InklingConfig;
    use super::super::config::tests::REAL;

    #[test]
    fn the_published_head_config_parses() {
        let config = InklingConfig::from_json_bytes(REAL).unwrap();
        let draft = config.mtp_config.unwrap();
        assert_eq!((draft.hidden_size, draft.num_hidden_layers, draft.drafted()), (2304, 3, 7));
        assert_eq!(draft.captured_visits(), [5, 23, 41]);
        assert!(draft.is_local(0) && !draft.is_local(1) && draft.is_local(2));
    }

    fn refused(edit: impl FnOnce(&mut serde_json::Value)) -> String {
        let mut value: serde_json::Value = serde_json::from_slice(REAL).unwrap();
        edit(&mut value["mtp_config"]);
        match InklingConfig::from_json_bytes(&serde_json::to_vec(&value).unwrap()) {
            Ok(_) => panic!("accepted"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn what_the_reference_refuses_is_refused() {
        assert!(refused(|c| c["hidden_size"] = 1024.into()).contains("hidden_size"));
        assert!(refused(|c| c["markov_head_type"] = "linear".into()).contains("markov_head_type"));
        assert!(refused(|c| c["q_bias"] = true.into()).contains("q_bias"));
        assert!(refused(|c| c["o_bias"] = true.into()).contains("o_bias"));
        assert!(refused(|c| c["target_layer_ids"] = vec![23, 5, 41, 48].into()).contains("target_layer_ids"));
        assert!(refused(|c| c["target_layer_ids"] = vec![5, 23, 41, 47].into()).contains("target_layer_ids"));
        assert!(refused(|c| c["target_layer_ids"] = vec![5, 5, 48].into()).contains("target_layer_ids"));
        assert!(refused(|c| c["surprise"] = 1.into()).contains("surprise"));
    }

    #[test]
    fn a_config_without_a_head_still_parses() {
        let mut value: serde_json::Value = serde_json::from_slice(REAL).unwrap();
        value.as_object_mut().unwrap().remove("mtp_config");
        let config = InklingConfig::from_json_bytes(&serde_json::to_vec(&value).unwrap()).unwrap();
        assert!(config.mtp_config.is_none());
    }
}

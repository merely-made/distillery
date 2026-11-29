// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A GGUF model as the Hugging Face files the importer already reads:
//! `config.json`, `tokenizer.json`, `tokenizer_config.json` and an f32
//! `model.safetensors`. Every metadata key of the architecture and every
//! tensor is either carried over or refused by name.

use std::io::{Read, Seek, Write};
use std::path::Path;

use serde_json::{Map, Value as Json, json};

use super::{Gguf, Value, bad};
use crate::infer::InferError;

fn unsupported(feature: impl Into<String>, detail: impl Into<String>) -> InferError {
    InferError::Unsupported {
        feature: feature.into(),
        detail: detail.into(),
    }
}

const BOS: &str = "tokenizer.ggml.bos_token_id";

/// GGUF architecture name, `model_type`, transformers class.
const ARCHITECTURES: &[(&str, &str, &str)] = &[("qwen3", "qwen3", "Qwen3ForCausalLM")];

/// A pre-tokenizer name and what it stands for: the normalizer and the split
/// pattern ahead of byte-level BPE. llama.cpp carries these as code, keyed by
/// the same name.
const PRE_TOKENIZERS: &[(&str, &str, &str)] = &[(
    "qwen2",
    "NFC",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)];

impl<R: Read + Seek> Gguf<R> {
    fn get(&self, key: &str) -> Result<&Value, InferError> {
        self.metadata()
            .get(key)
            .ok_or_else(|| bad(format!("metadata has no {key}")))
    }
    fn unsigned(&self, key: &str) -> Result<u64, InferError> {
        self.get(key)?
            .as_u64()
            .ok_or_else(|| bad(format!("{key} is not an unsigned integer")))
    }
    /// A float stored as f32, as the shortest decimal that names it.
    fn float(&self, key: &str) -> Result<f64, InferError> {
        let value = self
            .get(key)?
            .as_f64()
            .ok_or_else(|| bad(format!("{key} is not a float")))?;
        Ok((value as f32).to_string().parse().unwrap_or(value))
    }
    fn text(&self, key: &str) -> Result<&str, InferError> {
        self.get(key)?
            .as_str()
            .ok_or_else(|| bad(format!("{key} is not a string")))
    }
    fn list(&self, key: &str) -> Result<&[Value], InferError> {
        self.get(key)?
            .as_array()
            .ok_or_else(|| bad(format!("{key} is not an array")))
    }
    fn token(&self, key: &str) -> Result<&str, InferError> {
        let id = self.unsigned(key)?;
        self.list("tokenizer.ggml.tokens")?
            .get(id as usize)
            .and_then(Value::as_str)
            .ok_or_else(|| bad(format!("{key} names no token")))
    }

    /// The `config.json` of this model.
    pub fn config(&self) -> Result<Json, InferError> {
        let name = self.text("general.architecture")?;
        let &(_, model_type, class) = ARCHITECTURES
            .iter()
            .find(|row| row.0 == name)
            .ok_or_else(|| unsupported(format!("gguf architecture {name}"), "not converted"))?;
        const READ: &[&str] = &[
            "attention.head_count",
            "attention.head_count_kv",
            "attention.key_length",
            "attention.value_length",
            "attention.layer_norm_rms_epsilon",
            "block_count",
            "context_length",
            "embedding_length",
            "feed_forward_length",
            "rope.freq_base",
        ];
        let prefix = format!("{name}.");
        if let Some(key) = self
            .metadata()
            .keys()
            .filter_map(|key| key.strip_prefix(&prefix))
            .find(|key| !READ.contains(key))
        {
            return Err(unsupported(format!("gguf key {prefix}{key}"), "not read"));
        }
        let field = |key: &str| self.unsigned(&format!("{prefix}{key}"));
        let head = field("attention.key_length")?;
        if head != field("attention.value_length")? {
            return Err(unsupported("gguf attention", "key and value widths differ"));
        }
        let mut config = json!({
            "architectures": [class],
            "model_type": model_type,
            "hidden_act": "silu",
            "hidden_size": field("embedding_length")?,
            "intermediate_size": field("feed_forward_length")?,
            "num_hidden_layers": field("block_count")?,
            "num_attention_heads": field("attention.head_count")?,
            "num_key_value_heads": field("attention.head_count_kv")?,
            "head_dim": head,
            "max_position_embeddings": field("context_length")?,
            "rms_norm_eps": self.float(&format!("{prefix}attention.layer_norm_rms_epsilon"))?,
            "rope_theta": self.float(&format!("{prefix}rope.freq_base"))?,
            "vocab_size": self.list("tokenizer.ggml.tokens")?.len(),
            "tie_word_embeddings": !self.tensors().contains_key("output.weight"),
            "eos_token_id": self.unsigned("tokenizer.ggml.eos_token_id")?,
        });
        // Not every model has a beginning-of-text token.
        if self.metadata().contains_key(BOS) {
            config["bos_token_id"] = json!(self.unsigned(BOS)?);
        }
        Ok(config)
    }

    /// The `tokenizer.json` of this model, rebuilt from its vocabulary,
    /// merges, token types and pre-tokenizer name.
    ///
    /// A GGUF records an added token as control or user-defined by how it
    /// looks, so `special` here can differ from the original file for tokens
    /// such as `<|fim_prefix|>`. Encoding is unaffected; decoding that skips
    /// special tokens skips those too.
    pub fn tokenizer(&self) -> Result<Json, InferError> {
        let model = self.text("tokenizer.ggml.model")?;
        if model != "gpt2" {
            return Err(unsupported(format!("gguf tokenizer model {model}"), "byte-level BPE (gpt2) is rebuilt"));
        }
        let pre = self.text("tokenizer.ggml.pre")?;
        let &(_, normalizer, pattern) = PRE_TOKENIZERS
            .iter()
            .find(|row| row.0 == pre)
            .ok_or_else(|| unsupported(format!("gguf pre-tokenizer {pre}"), "not in the table"))?;
        let tokens = self.list("tokenizer.ggml.tokens")?;
        let types = self.list("tokenizer.ggml.token_type")?;
        if tokens.len() != types.len() {
            return Err(bad("token and token type counts differ"));
        }
        let (mut vocab, mut added) = (Map::new(), Vec::new());
        for (id, (token, kind)) in tokens.iter().zip(types).enumerate() {
            let token = token.as_str().ok_or_else(|| bad("a token is not a string"))?;
            match kind.as_u64() {
                Some(1) => {
                    vocab.insert(token.to_owned(), json!(id));
                }
                // Control, then user-defined.
                Some(kind @ (3 | 4)) => added.push(json!({
                    "id": id, "content": token, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": kind == 3,
                })),
                // An unused slot: no text encodes to it.
                Some(5) => {}
                _ => return Err(unsupported(format!("gguf token type {kind:?}"), format!("token {id}"))),
            }
        }
        let merges = self
            .list("tokenizer.ggml.merges")?
            .iter()
            .map(|merge| {
                merge
                    .as_str()
                    .and_then(|pair| pair.split_once(' '))
                    .map(|(left, right)| json!([left, right]))
                    .ok_or_else(|| bad("a merge is not two tokens"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let byte_level = json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false,
        });
        Ok(json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": { "type": normalizer },
            "pre_tokenizer": { "type": "Sequence", "pretokenizers": [
                { "type": "Split", "pattern": { "Regex": pattern }, "behavior": "Isolated", "invert": false },
                byte_level,
            ]},
            "post_processor": byte_level,
            "decoder": byte_level,
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
                "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false,
                "ignore_merges": false, "vocab": vocab, "merges": merges,
            },
        }))
    }

    /// A `tokenizer_config.json` carrying the chat template and its tokens.
    pub fn tokenizer_config(&self) -> Result<Json, InferError> {
        Ok(json!({
            "chat_template": self.text("tokenizer.chat_template")?,
            "bos_token": if self.metadata().contains_key(BOS) { json!(self.token(BOS)?) } else { Json::Null },
            "eos_token": self.token("tokenizer.ggml.eos_token_id")?,
        }))
    }

    /// Write every tensor as f32 safetensors under its Hugging Face name, one
    /// tensor in memory at a time. `limit` bounds a tensor as stored.
    pub fn write_safetensors(&mut self, out: &mut impl Write, limit: u64) -> Result<(), InferError> {
        let io = |error: std::io::Error| InferError::Backend(format!("write safetensors: {error}"));
        let layers = self.unsigned(&format!("{}.block_count", self.text("general.architecture")?))?;
        let mut header = Map::new();
        let mut order = Vec::new();
        let mut offset = 0u64;
        for (name, info) in self.tensors() {
            let target = hugging_face_name(name, layers)
                .ok_or_else(|| unsupported(format!("gguf tensor {name}"), "no place in this architecture"))?;
            let end = offset + info.values * 4;
            // GGUF lists dimensions innermost first.
            let shape: Vec<u64> = info.dims.iter().rev().copied().collect();
            header.insert(target, json!({ "dtype": "F32", "shape": shape, "data_offsets": [offset, end] }));
            order.push(name.clone());
            offset = end;
        }
        let mut text = Json::Object(header).to_string().into_bytes();
        text.resize(text.len().next_multiple_of(8), b' ');
        out.write_all(&(text.len() as u64).to_le_bytes()).map_err(io)?;
        out.write_all(&text).map_err(io)?;
        for name in order {
            for value in self.read_f32(&name, limit)? {
                out.write_all(&value.to_le_bytes()).map_err(io)?;
            }
        }
        out.flush().map_err(io)
    }
}

/// The transformers name of a llama.cpp tensor in a model of `layers` blocks.
fn hugging_face_name(name: &str, layers: u64) -> Option<String> {
    match name {
        "token_embd.weight" => return Some("model.embed_tokens.weight".into()),
        "output_norm.weight" => return Some("model.norm.weight".into()),
        "output.weight" => return Some("lm_head.weight".into()),
        _ => {}
    }
    let (index, part) = name.strip_prefix("blk.")?.split_once('.')?;
    let layer = index.parse::<u64>().ok().filter(|layer| *layer < layers && layer.to_string() == index)?;
    let part = match part {
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        _ => return None,
    };
    Some(format!("model.layers.{layer}.{part}"))
}

/// Convert the GGUF at `source` into a model directory at `directory`.
pub fn convert_to_directory(source: &Path, directory: &Path, limit: u64) -> Result<(), InferError> {
    let io = |error: std::io::Error| InferError::Backend(format!("gguf conversion: {error}"));
    let mut gguf = Gguf::open(std::io::BufReader::new(std::fs::File::open(source).map_err(io)?))?;
    // Refuse what cannot be converted before writing a large file.
    let files = [
        ("config.json", gguf.config()?),
        ("tokenizer.json", gguf.tokenizer()?),
        ("tokenizer_config.json", gguf.tokenizer_config()?),
    ];
    std::fs::create_dir_all(directory).map_err(io)?;
    for (name, value) in files {
        std::fs::write(directory.join(name), value.to_string()).map_err(io)?;
    }
    let weights = std::fs::File::create(directory.join("model.safetensors")).map_err(io)?;
    gguf.write_safetensors(&mut std::io::BufWriter::new(weights), limit)
}

#[cfg(test)]
mod tests {
    use super::hugging_face_name;

    #[test]
    fn tensors_map_by_name_or_not_at_all() {
        let name = |gguf| hugging_face_name(gguf, 28);
        assert_eq!(name("token_embd.weight").unwrap(), "model.embed_tokens.weight");
        assert_eq!(name("blk.27.attn_q.weight").unwrap(), "model.layers.27.self_attn.q_proj.weight");
        assert_eq!(name("blk.0.ffn_norm.weight").unwrap(), "model.layers.0.post_attention_layernorm.weight");
        for refused in ["blk.28.attn_q.weight", "blk.01.attn_q.weight", "blk.0.attn_q.bias", "v.patch_embd.weight", "blk.x.attn_q.weight"] {
            assert!(name(refused).is_none(), "{refused}");
        }
    }
}

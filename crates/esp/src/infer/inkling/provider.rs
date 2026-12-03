// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The Inkling body behind the provider seam: a checkpoint directory opened
//! into a [`DecoderProvider`], and its chat template for callers that render
//! messages above the provider.
//!
//! The directory holds `config.json`, `tokenizer.json`, `tokenizer_config.json`
//! (its `eos_token`), `chat_template.jinja` and the weights the index names.

use std::path::Path;

use burn::tensor::Device;
use tokenizers::Tokenizer;

use super::{Checkpoint, ExpertHold, InklingConfig, InklingModel, InklingSettings, OrdinaryHold};
use crate::infer::InferError;
use crate::infer::decoder::DecoderProvider;

fn read(directory: &Path, name: &str) -> Result<Vec<u8>, InferError> {
    std::fs::read(directory.join(name)).map_err(|error| InferError::InvalidConfig(format!("inkling: {name}: {error}")))
}

/// The `eos_token` of a `tokenizer_config.json`, a string or `{"content": ..}`.
fn eos_token(config: &[u8]) -> Result<String, InferError> {
    let config: serde_json::Value = serde_json::from_slice(config)
        .map_err(|error| InferError::InvalidConfig(format!("inkling: tokenizer_config.json: {error}")))?;
    let token = &config["eos_token"];
    token.as_str().or_else(|| token["content"].as_str()).map(str::to_owned).ok_or_else(|| {
        InferError::InvalidConfig("inkling: tokenizer_config.json names no eos_token".into())
    })
}

/// How the settings hold the weights, in plain words.
fn quantization(settings: &InklingSettings) -> String {
    let experts = match settings.experts {
        ExpertHold::AsStored => "NVFP4/MXFP8 experts as stored",
        ExpertHold::Decoded => "NVFP4/MXFP8 experts decoded to f32",
    };
    let ordinary = match settings.ordinary {
        OrdinaryHold::Half => "half-float other weights",
        OrdinaryHold::F32 => "f32 other weights",
    };
    format!("{experts}, {ordinary}")
}

/// Open `directory` as a provider on `device`. The model ends on the config's
/// eos id and the tokenizer's eos token. The prompt is taken literally: the
/// template is rendered above the provider (see [`chat_template`]).
/// `placement` names where the model runs and goes into the capability's
/// loader.
///
/// # Errors
/// When a file is missing or malformed, the weights do not match the config,
/// or the model does not load.
pub fn open_provider(
    directory: &Path,
    settings: &InklingSettings,
    device: &Device,
    model_id: &str,
    placement: &str,
) -> Result<DecoderProvider<InklingModel>, InferError> {
    let config = InklingConfig::from_json_bytes(&read(directory, "config.json")?)?;
    let tokenizer = Tokenizer::from_bytes(read(directory, "tokenizer.json")?)
        .map_err(|error| InferError::InvalidConfig(format!("inkling: tokenizer.json: {error}")))?;
    let eos = eos_token(&read(directory, "tokenizer_config.json")?)?;
    let checkpoint = Checkpoint::open(directory, &config)?;
    let model = InklingModel::load(checkpoint, settings, device)?;
    Ok(DecoderProvider::from_parts(model, tokenizer, model_id, placement)
        .with_literal_prompt()
        .with_template_eos(&eos)
        .with_quantization(quantization(settings)))
}

/// The checkpoint's `chat_template.jinja`, with the special tokens from its
/// `tokenizer_config.json`.
///
/// # Errors
/// When a file is missing or the template does not parse.
#[cfg(feature = "chat-template")]
pub fn chat_template(directory: &Path) -> Result<crate::infer::chat::ChatTemplate, InferError> {
    let source = String::from_utf8(read(directory, "chat_template.jinja")?)
        .map_err(|_| InferError::InvalidConfig("inkling: chat_template.jinja is not UTF-8".into()))?;
    let config = read(directory, "tokenizer_config.json")?;
    let json: serde_json::Value = serde_json::from_slice(&config)
        .map_err(|error| InferError::InvalidConfig(format!("inkling: tokenizer_config.json: {error}")))?;
    let bos = json["bos_token"].as_str().or_else(|| json["bos_token"]["content"].as_str()).unwrap_or_default();
    crate::infer::chat::ChatTemplate::from_source(&source, bos, &eos_token(&config)?)
}

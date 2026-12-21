use std::path::Path;

use burn::tensor::Device;
use tokenizers::Tokenizer;

use super::{Checkpoint, ExpertHold, InklingConfig, InklingModel, InklingSettings, OrdinaryHold};
use crate::infer::InferError;
use crate::infer::decoder::DecoderProvider;

fn read(directory: &Path, name: &str) -> Result<Vec<u8>, InferError> {
    std::fs::read(directory.join(name)).map_err(|error| InferError::InvalidConfig(format!("inkling: {name}: {error}")))
}

fn eos_token(config: &[u8]) -> Result<String, InferError> {
    let config: serde_json::Value = serde_json::from_slice(config)
        .map_err(|error| InferError::InvalidConfig(format!("inkling: tokenizer_config.json: {error}")))?;
    let token = &config["eos_token"];
    token.as_str().or_else(|| token["content"].as_str()).map(str::to_owned).ok_or_else(|| {
        InferError::InvalidConfig("inkling: tokenizer_config.json names no eos_token".into())
    })
}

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

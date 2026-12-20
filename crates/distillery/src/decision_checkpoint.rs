use crate::decision::{ChatPrompt, DecideError, ModelDecider};
use eidetic::ManifestId;
use esp::infer::InferError;
use esp::infer::decoder::{
    DecoderConfig, DecoderProvider, WeightFormat,
    checkpoint::CheckpointReader,
    streaming::{LayerSource, StreamingOptions},
    weight_format::convert_artifact,
};
use serde::Serialize;
use std::{path::Path, sync::Arc};

struct Layers(Vec<Arc<Vec<u8>>>);

impl LayerSource for Layers {
    fn read_layer(&self, index: usize, limit: usize) -> Result<Vec<u8>, InferError> {
        self.read_layer_shared(index, limit)
            .map(|bytes| (*bytes).clone())
    }

    fn read_layer_shared(&self, index: usize, limit: usize) -> Result<Arc<Vec<u8>>, InferError> {
        self.0
            .get(index)
            .filter(|b| b.len() <= limit)
            .cloned()
            .ok_or_else(|| {
                InferError::InvalidWeights("absent or oversized checkpoint layer".into())
            })
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Placement {
    ResidentF32,
    StreamedF32,
    ResidentQ8,
}

#[derive(Serialize)]
pub struct CheckpointReceipt {
    pub config: ManifestId,
    pub tokenizer: ManifestId,
    pub shared: ManifestId,
    pub layers: Vec<ManifestId>,
    pub placement: Placement,
    pub model_ref: ManifestId,
    pub device: String,
}

pub fn load_checkpoint(
    directory: &Path,
    model_id: &str,
    placement: Placement,
    prompt: ChatPrompt,
) -> Result<(ModelDecider, CheckpointReceipt), DecideError> {
    load_checkpoint_on(
        directory,
        model_id,
        placement,
        prompt,
        crate::inference::GpuClasses::DiscreteOrIntegrated,
    )
}

pub fn load_checkpoint_on(
    directory: &Path,
    model_id: &str,
    placement: Placement,
    prompt: ChatPrompt,
    classes: crate::inference::GpuClasses,
) -> Result<(ModelDecider, CheckpointReceipt), DecideError> {
    let read = |name: &str| {
        std::fs::read(directory.join(name)).map_err(|e| DecideError::Failed(format!("{name}: {e}")))
    };
    let config_bytes = read("config.json")?;
    let tokenizer_bytes = read("tokenizer.json")?;
    let cfg = DecoderConfig::from_json_bytes(&config_bytes)?;
    if cfg.moe.is_some() {
        return Err(DecideError::Unsupported(
            "decision comparison accepts dense checkpoints".into(),
        ));
    }
    let (device, facts) =
        crate::inference::gpu_inference_device(classes).map_err(DecideError::Unsupported)?;
    let format = match placement {
        Placement::ResidentQ8 => WeightFormat::Q8Block32,
        _ => WeightFormat::F32,
    };
    format.validate_device(&device)?;
    let prepare = |bytes: Vec<u8>| match placement {
        Placement::ResidentQ8 => convert_artifact(&bytes, format),
        _ => Ok(bytes),
    };
    let options = StreamingOptions::default();
    let mut reader = CheckpointReader::open(directory, &cfg)?;
    let shared_bytes = prepare(reader.shared_bytes(options.max_shared_bytes)?)?;
    let shared = ManifestId::of_blob(&shared_bytes);
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    let mut layer_ids = Vec::with_capacity(cfg.num_hidden_layers);
    for index in 0..cfg.num_hidden_layers {
        let bytes = prepare(reader.layer_bytes(index, options.max_layer_bytes)?)?;
        layer_ids.push(ManifestId::of_blob(&bytes));
        layers.push(Arc::new(bytes));
    }
    let config = ManifestId::of_blob(&config_bytes);
    let tokenizer = ManifestId::of_blob(&tokenizer_bytes);
    let manifest = serde_json::to_vec(&("decision-checkpoint/v1", config, shared, &layer_ids))
        .map_err(|e| DecideError::Failed(e.to_string()))?;
    let model_ref = ManifestId::of_blob(&manifest);
    let provider = DecoderProvider::from_layer_source_with_format(
        &config_bytes,
        &tokenizer_bytes,
        &shared_bytes,
        Box::new(Layers(layers)),
        options,
        model_id,
        format!("burn-wgpu {placement:?} on {facts}"),
        &device,
        format,
    )?;
    let provider = match placement {
        Placement::StreamedF32 => provider.with_layer_cache(2 * 1024 * 1024 * 1024)?,
        _ => provider.with_resident_layers()?,
    };
    let provider = provider
        .with_literal_prompt()
        .with_template_eos(prompt.eos());
    let decider = ModelDecider::bind(provider, model_ref, tokenizer, prompt)?;
    Ok((
        decider,
        CheckpointReceipt {
            config,
            tokenizer,
            shared,
            layers: layer_ids,
            placement,
            model_ref,
            device: facts.to_string(),
        },
    ))
}

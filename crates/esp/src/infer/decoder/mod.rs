#[cfg(test)]
mod architecture_tests;
pub mod attention;
pub mod body;
#[cfg(not(target_family = "wasm"))]
pub mod checkpoint;
pub mod config;
mod constraint;
pub mod drafting;
#[cfg(test)]
mod drafting_tests;
#[cfg(test)]
mod drafting_record_tests;
pub mod generate;
#[cfg(feature = "decoder-wgpu")]
pub mod gpu_probe;
pub mod layer;
pub mod loader;
#[cfg(feature = "decoder-lora")]
pub mod lora;
pub mod model;
pub mod moe;
mod prompt_images;
pub mod provider;
pub mod rejection;
mod rejection_loop;
mod rejection_step;
#[cfg(test)]
mod rejection_tests;
pub mod sample;
pub mod stage;
pub mod streaming;
pub mod tensors;
pub mod weight_format;
pub use weight_format::WeightFormat;
#[cfg(feature = "decoder-lora")]
pub mod train;
#[cfg(feature = "decoder-autodiff")]
pub mod train_autodiff;
#[cfg(feature = "decoder-lora")]
pub mod train_autodiff_settings;

pub use attention::{DecoderAttention, LayerKvCache, LlamaRotaryEncoding};
pub use body::{Body, ImageSlot};
pub use config::DecoderConfig;
pub use generate::{
    AsyncGenerationOutcome, TokenPicker, generate_ids, generate_ids_with, generate_ids_with_async,
    generate_ids_with_async_controlled,
};
pub use layer::{DecoderLayer, LoadedDecoderLayer};
pub use loader::load_decoder_from_bytes;
pub use model::{DecoderModel, KvCache, LoadedDecoder};

#[cfg(feature = "decoder-wgpu")]
use burn::tensor::Device;
#[cfg(feature = "decoder-wgpu")]
pub use gpu_probe::{DecoderGpuKind, GpuAdapterFacts, GpuDeviceType, best_gpu, probe_gpu_adapter};
#[cfg(feature = "decoder-lora")]
pub use lora::{PEFT_LORA_NDARRAY_LOADER, PeftLoraAdapterLoader};
pub use provider::{DecoderGeneration, DecoderProvider};
pub use sample::Sampler;
#[cfg(feature = "decoder-lora")]
pub use train::{
    LoraTrainerSettings, TRAINED_ADAPTER_FORMAT_VERSION, TRAINED_PEFT_VERSION, TrainedLoraAdapter,
    TrainingCase, expected_token_rank, ranking_tally, train_peft_lora, train_peft_lora_controlled,
};
#[cfg(feature = "decoder-autodiff")]
pub use train_autodiff::{train_peft_lora_autodiff, train_peft_lora_autodiff_controlled};
#[cfg(feature = "decoder-lora")]
pub use train_autodiff_settings::{
    AutodiffLoraSettings, TRAINED_ADAPTER_FORMAT_VERSION_AUTODIFF, TRAINED_PEFT_VERSION_AUTODIFF,
};

pub use burn::tensor::Device as DecoderDevice;

#[cfg(feature = "decoder-wgpu")]
pub type WgpuDecoderProvider = DecoderProvider;

#[cfg(feature = "decoder-wgpu")]
pub fn load_wgpu_provider(
    config_bytes: &[u8],
    tokenizer_bytes: &[u8],
    weights_bytes: &[u8],
    model_id: impl Into<String>,
) -> Result<WgpuDecoderProvider, crate::infer::provider::InferError> {
    DecoderProvider::from_bytes(
        config_bytes,
        tokenizer_bytes,
        weights_bytes,
        model_id,
        "burn-wgpu",
        &Device::wgpu(best_gpu()?.0),
    )
}

#[cfg(test)]
pub(crate) mod test_support {
    use burn::tensor::{Device, Tensor, TensorData};

    use super::config::DecoderConfig;

    pub fn det_vec(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i + salt * 7919) as f32) * 0.618_034).sin() * 0.05)
            .collect()
    }

    pub fn t2(a: usize, b: usize, salt: usize, dev: &Device) -> Tensor<2> {
        Tensor::from_data(TensorData::new(det_vec(a * b, salt), [a, b]), dev)
    }

    pub fn t1_ones(n: usize, dev: &Device) -> Tensor<1> {
        Tensor::ones([n], dev)
    }

    pub fn tiny_config() -> DecoderConfig {
        DecoderConfig {
            moe: None,
            model_type: None,
            head_dim: None,
            attention_bias: false,
            sliding_window: None,
            use_sliding_window: None,
            max_window_layers: None,
            layer_types: None,
            rope_scaling: None,
            vocab_size: 32,
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: Some(2),
            max_position_embeddings: 16,
            rms_norm_eps: 1.0e-5,
            rope_theta: 10_000.0,
            tie_word_embeddings: false,
            eos_token_id: Vec::new(),
        }
    }
}

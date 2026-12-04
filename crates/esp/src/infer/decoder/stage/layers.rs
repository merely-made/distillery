// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A llama-family decoder stage: one contiguous layer range and its KV cache.

use std::sync::Mutex;

use burn::tensor::{Device, Tensor};

use super::super::streaming::{LayerSource, StreamingOptions};
use super::super::{DecoderConfig, DecoderLayer, LayerKvCache, LlamaRotaryEncoding, WeightFormat};
use super::wire::{HIDDEN, SCORES, ServedStage, WireCall, decode_hidden, encode_hidden};
use super::{LayerRange, StageExecutor};
use crate::infer::InferError;

struct Cache {
    layers: Vec<LayerKvCache>,
    position: usize,
    failed: bool,
}

/// Resident weights for exactly one contiguous layer range. No embeddings,
/// tokenizer, full-model source or durable persona data. The final range may
/// additionally own its normalization and output head.
pub struct DecoderStage {
    layers: Vec<DecoderLayer>,
    rope: LlamaRotaryEncoding,
    config: DecoderConfig,
    range: LayerRange,
    format: WeightFormat,
    options: StreamingOptions,
    device: Device,
    cache: Mutex<Cache>,
    output: Option<(burn::nn::RmsNorm, super::super::model::OutputHead)>,
}

impl std::fmt::Debug for DecoderStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecoderStage")
            .field("range", &self.range)
            .finish_non_exhaustive()
    }
}

impl DecoderStage {
    pub fn from_source(
        config: DecoderConfig,
        range: LayerRange,
        source: &dyn LayerSource,
        options: StreamingOptions,
        format: WeightFormat,
        device: &Device,
    ) -> Result<Self, InferError> {
        range.validate(config.num_hidden_layers)?;
        options.validate()?;
        format.validate_device(device)?;
        if cfg!(target_family = "wasm") {
            return Err(InferError::Unsupported {
                feature: "native layer stages".into(),
                detail: "stage draining requires synchronous device execution".into(),
            });
        }
        let mut layers = Vec::with_capacity(range.end - range.first);
        for index in range.first..range.end {
            let bytes = source.read_layer(index, options.max_layer_bytes)?;
            if bytes.len() > options.max_layer_bytes {
                return Err(InferError::InvalidWeights(
                    "stage layer exceeds artifact budget".into(),
                ));
            }
            let tensors = safetensors::SafeTensors::deserialize(&bytes)
                .map_err(|e| InferError::InvalidWeights(e.to_string()))?;
            super::super::loader::validate_layer_names(&config, &tensors, index)?;
            let loaded = super::super::loader::load_decoder_layer_with_mode(
                &config,
                &tensors,
                index,
                device,
                format,
                super::super::loader::ExpertMode::Resident(source, options.max_layer_bytes),
            )?;
            layers.push(DecoderLayer::from_loaded(&config, loaded, device));
        }
        Self::from_layers(config, range, layers, options, format, device)
    }

    fn from_layers(
        config: DecoderConfig,
        range: LayerRange,
        layers: Vec<DecoderLayer>,
        options: StreamingOptions,
        format: WeightFormat,
        device: &Device,
    ) -> Result<Self, InferError> {
        range.validate(config.num_hidden_layers)?;
        if layers.len() != range.end - range.first {
            return Err(InferError::InvalidWeights(
                "stage layer count disagrees with range".into(),
            ));
        }
        let rope = LlamaRotaryEncoding::for_config(&config, device);
        Ok(Self {
            cache: Mutex::new(Cache {
                layers: (0..layers.len()).map(|_| LayerKvCache::default()).collect(),
                position: 0,
                failed: false,
            }),
            layers,
            rope,
            config,
            range,
            format,
            options,
            device: device.clone(),
            output: None,
        })
    }

    pub fn range(&self) -> LayerRange {
        self.range
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn format(&self) -> WeightFormat {
        self.format
    }

    /// The final range owns normalization and the output projection. Tied
    /// heads reuse the embedding's tensor; an untied embedding is dropped.
    pub fn with_output(
        mut self,
        shared: super::super::model::LoadedDecoder,
    ) -> Result<Self, InferError> {
        if self.range.end != self.config.num_hidden_layers || !shared.layers.is_empty() {
            return Err(InferError::InvalidWeights(
                "only the final stage may own the output head".into(),
            ));
        }
        let head = shared
            .lm_head_w
            .unwrap_or_else(|| shared.embed_w.transpose());
        self.output = Some((
            super::super::layer::rms_norm_from_loaded(
                shared.final_norm_gamma,
                self.config.rms_norm_eps,
                &self.device,
            ),
            super::super::model::OutputHead(vec![
                super::super::attention::linear_no_bias_from_loaded(head, &self.device),
            ]),
        ));
        Ok(self)
    }

    pub(crate) fn with_output_shards(
        mut self,
        shared: super::super::model::LoadedSharedShards,
    ) -> Result<Self, InferError> {
        if self.format != WeightFormat::F32 {
            return Err(InferError::Unsupported {
                feature: "shared-row stage format".into(),
                detail: "shared-row shards are qualified for f32 execution".into(),
            });
        }
        if self.range.end != self.config.num_hidden_layers {
            return Err(InferError::InvalidWeights(
                "only the final stage may own the output head".into(),
            ));
        }
        let head = shared.head.unwrap_or_else(|| {
            shared
                .embed
                .into_iter()
                .map(|weight| weight.transpose())
                .collect()
        });
        self.output = Some((
            super::super::layer::rms_norm_from_loaded(
                shared.norm,
                self.config.rms_norm_eps,
                &self.device,
            ),
            super::super::model::OutputHead(
                head.into_iter()
                    .map(|weight| {
                        super::super::attention::linear_no_bias_from_loaded(weight, &self.device)
                    })
                    .collect(),
            ),
        ));
        Ok(self)
    }

    /// One v2 frame holding `hidden` in, one out: `hidden` again, or the
    /// final range's last-position `scores`.
    pub fn forward_bytes(
        &self,
        bytes: &[u8],
        start: usize,
        limit: usize,
    ) -> Result<Vec<u8>, InferError> {
        if bytes.len() > limit {
            return Err(InferError::InvalidRequest("hidden wire budget".into()));
        }
        let hidden = decode_hidden(
            bytes,
            HIDDEN,
            self.config.hidden_size,
            self.config.max_position_embeddings,
            self.format,
            &self.device,
        )?;
        let name = if self.output.is_some() { SCORES } else { HIDDEN };
        encode_hidden(name, self.forward(hidden, start)?, limit)
    }

    /// Synchronize before the lease releases its hardware guard.
    pub fn drain(&self) -> Result<(), InferError> {
        self.device
            .sync()
            .map_err(|e| InferError::Backend(format!("drain stage: {e}")))
    }
}

impl ServedStage for DecoderStage {
    fn forward_wire(&self, call: WireCall, bytes: &[u8], limit: usize) -> Result<Vec<u8>, InferError> {
        if call.capture {
            return Err(InferError::InvalidRequest("a llama stage captures nothing".into()));
        }
        self.forward_bytes(bytes, call.start, limit)
    }
    fn drain(&self) -> Result<(), InferError> {
        DecoderStage::drain(self)
    }
}

impl StageExecutor for DecoderStage {
    fn forward(&self, mut hidden: Tensor<3>, start: usize) -> Result<Tensor<3>, InferError> {
        let [batch, seq, width] = hidden.dims();
        if batch != 1
            || seq == 0
            || width != self.config.hidden_size
            || hidden.dtype() != self.format.activation_dtype()
            || start
                .checked_add(seq)
                .is_none_or(|end| end > self.config.max_position_embeddings)
        {
            return Err(InferError::InvalidRequest(
                "stage hidden shape, dtype or context".into(),
            ));
        }
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| InferError::Backend("stage cache poisoned".into()))?;
        if start == 0 {
            cache.layers = (0..self.layers.len())
                .map(|_| LayerKvCache::default())
                .collect();
            cache.position = 0;
            cache.failed = false;
        }
        if cache.failed || cache.position != start || (start != 0 && seq != 1) {
            return Err(InferError::InvalidRequest(
                "stage KV position mismatch; restart from checkpoint".into(),
            ));
        }
        // Any partial layer failure invalidates this cache until a full prefill.
        cache.failed = true;
        for (layer, kv) in self.layers.iter().zip(cache.layers.iter_mut()) {
            hidden = layer.forward_cached_chunked(
                hidden,
                &self.rope,
                kv,
                start,
                self.options.query_chunk,
            )?;
        }
        if let Some((norm, head)) = &self.output {
            let [batch, seq, width] = hidden.dims();
            hidden = head
                .forward(norm.forward(hidden.slice([0..batch, seq - 1..seq, 0..width])))
                .cast(burn::tensor::DType::F32);
        }
        self.drain()?;
        cache.position += seq;
        cache.failed = false;
        Ok(hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::decoder::{model::tests::det_loaded, test_support::tiny_config};

    #[test]
    fn disjoint_stages_match_full_layers_and_enforce_positions() {
        let config = tiny_config();
        let device = Device::flex();
        let loaded = det_loaded(&config, &device);
        let rope = LlamaRotaryEncoding::new(
            config.max_position_embeddings,
            config.head_dim(),
            config.rope_theta,
            &device,
        );
        let layers: Vec<_> = loaded
            .layers
            .into_iter()
            .map(|l| DecoderLayer::from_loaded(&config, l, &device))
            .collect();
        let mut full_cache = [LayerKvCache::default(), LayerKvCache::default()];
        let mut separate = det_loaded(&config, &device).layers.into_iter();
        let mut stage = |first: usize| {
            DecoderStage::from_layers(
                config.clone(),
                LayerRange { first, end: first + 1 },
                vec![DecoderLayer::from_loaded(&config, separate.next().unwrap(), &device)],
                StreamingOptions::default(),
                WeightFormat::F32,
                &device,
            )
            .unwrap()
        };
        let (first, last) = (stage(0), stage(1));
        for (start, seq) in [(0, 3), (3, 1), (4, 1)] {
            let input = Tensor::<3>::ones([1, seq, config.hidden_size], &device);
            let mut expected = input.clone();
            for (layer, kv) in layers.iter().zip(&mut full_cache) {
                expected = layer.forward_cached(expected, &rope, kv, start);
            }
            // Through the wire, as a host relays it.
            let call = WireCall { start, ..WireCall::default() };
            let bytes = encode_hidden(HIDDEN, input, 1 << 16).unwrap();
            let bytes = first.forward_wire(call, &bytes, 1 << 16).unwrap();
            let bytes = last.forward_wire(call, &bytes, 1 << 16).unwrap();
            let actual = decode_hidden(&bytes, HIDDEN, config.hidden_size, 8, WeightFormat::F32, &device).unwrap();
            assert_eq!(actual.into_data(), expected.into_data());
        }
        assert!(
            first
                .forward(Tensor::ones([1, 1, config.hidden_size], &device), 4)
                .is_err()
        );
        assert!(
            first
                .forward(Tensor::ones([1, 3, config.hidden_size], &device), 0)
                .is_ok()
        );
        assert!(first.rewind(WireCall::default(), 0).is_err(), "llama stages rebuild from 0");
        let capture = WireCall { capture: true, ..WireCall::default() };
        let bytes = encode_hidden(HIDDEN, Tensor::ones([1, 1, config.hidden_size], &device), 1 << 16).unwrap();
        assert!(first.forward_wire(capture, &bytes, 1 << 16).is_err());
    }
}

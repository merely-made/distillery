mod layers;
pub mod wire;

pub use layers::DecoderStage;
pub use wire::{
    HIDDEN, NamedTensor, SCORES, STAGE_WIRE_VERSION, ServedStage, WireCall, WireLimits,
    decode_hidden, decode_tensors, encode_hidden, encode_tensors,
};

use burn::tensor::Tensor;
use serde::{Deserialize, Serialize};

use super::{DecoderConfig, WeightFormat};
use crate::infer::InferError;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerRange {
    pub first: usize,
    pub end: usize,
}

impl LayerRange {
    pub fn validate(self, layers: usize) -> Result<(), InferError> {
        if self.first >= self.end || self.end > layers {
            return Err(InferError::InvalidConfig(
                "empty or out-of-model stage range".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageCapacity {
    pub device: [u8; 32],
    pub layer_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageAssignment {
    pub device: [u8; 32],
    pub range: LayerRange,
}

pub fn layer_resident_bytes(
    config: &DecoderConfig,
    format: WeightFormat,
) -> Result<u64, InferError> {
    if config.num_attention_heads == 0 || config.kv_heads() == 0 || config.hidden_size == 0 {
        return Err(InferError::InvalidConfig(
            "invalid stage head dimensions".into(),
        ));
    }
    let h = config.hidden_size as u128;
    let kv = config.kv_heads() as u128 * config.head_dim() as u128;
    let inter = config.intermediate_size as u128;
    let mlp = if let Some(moe) = &config.moe {
        if format != WeightFormat::F32 {
            return Err(InferError::Unsupported {
                feature: "MoE stage format".into(),
                detail: "only f32 expert execution is qualified".into(),
            });
        }
        let bank = h
            .saturating_mul(3)
            .saturating_mul(
                (moe.num_experts as u128)
                    .saturating_mul(moe.moe_intermediate_size as u128)
                    .saturating_add(moe.shared_expert_intermediate_size as u128),
            )
            .saturating_add(h.saturating_mul(moe.num_experts as u128 + 1));
        if (0..config.num_hidden_layers).any(|index| !config.layer_is_moe(index)) {
            bank.max(h.saturating_mul(inter).saturating_mul(3))
        } else {
            bank
        }
    } else {
        h.saturating_mul(inter).saturating_mul(3)
    };
    let projections = h
        .saturating_mul(config.query_width() as u128)
        .saturating_mul(2)
        .saturating_add(h.saturating_mul(kv).saturating_mul(2))
        .saturating_add(mlp);
    let scalar = if format == WeightFormat::F32 { 4 } else { 2 };
    let extra = (if config.qkv_bias() {
        config.query_width() as u128 + 2 * kv
    } else {
        0
    }) + (if config.output_bias() { h } else { 0 })
        + (if config.qk_norm() {
            2 * config.head_dim() as u128
        } else {
            0
        });
    let weights = match format {
        WeightFormat::Q8Block32 => projections
            .saturating_add(projections / 32 * 4)
            .saturating_add((2 * h + extra) * scalar),
        WeightFormat::Q4Block32 => (projections / 2)
            .saturating_add(projections / 32 * 4)
            .saturating_add((2 * h + extra) * scalar),
        _ => projections
            .saturating_add(2 * h + extra)
            .saturating_mul(scalar),
    };
    u64::try_from(
        weights.saturating_add(
            kv.saturating_mul(config.max_position_embeddings as u128)
                .saturating_mul(2 * scalar),
        ),
    )
    .map_err(|_| InferError::InvalidConfig("stage resident payload size overflow".into()))
}

pub fn assign_ranges(
    costs: &[u64],
    devices: &[StageCapacity],
) -> Result<Vec<StageAssignment>, InferError> {
    if costs.is_empty()
        || costs.contains(&0)
        || devices.is_empty()
        || devices
            .iter()
            .enumerate()
            .any(|(i, d)| devices[..i].iter().any(|p| p.device == d.device))
    {
        return Err(InferError::InvalidConfig(
            "invalid stage costs or duplicate devices".into(),
        ));
    }
    let mut first = 0;
    let mut ranges = Vec::new();
    for device in devices {
        let mut end = first;
        let mut left = device.layer_bytes;
        while end < costs.len() && costs[end] <= left {
            left -= costs[end];
            end += 1;
        }
        if end > first {
            ranges.push(StageAssignment {
                device: device.device,
                range: LayerRange { first, end },
            });
            first = end;
        }
        if first == costs.len() {
            return Ok(ranges);
        }
    }
    Err(InferError::InvalidConfig(
        "available stage memory cannot hold all layers".into(),
    ))
}

pub trait StageExecutor: std::fmt::Debug + Send + Sync {
    fn session_id(&self) -> Option<&str> {
        None
    }
    fn returns_logits(&self) -> bool {
        false
    }
    fn forward(&self, hidden: Tensor<3>, start: usize) -> Result<Tensor<3>, InferError>;
}

pub type StageHidden = Tensor<3>;

#[cfg(test)]
mod tests {
    use super::super::test_support::tiny_config;
    use super::*;

    #[test]
    fn ranges_honor_runtime_budgets_and_distinct_devices() {
        let devices = [
            StageCapacity {
                device: [1; 32],
                layer_bytes: 21,
            },
            StageCapacity {
                device: [2; 32],
                layer_bytes: 30,
            },
        ];
        assert_eq!(
            assign_ranges(&[10, 11, 12, 13], &devices).unwrap(),
            vec![
                StageAssignment {
                    device: [1; 32],
                    range: LayerRange { first: 0, end: 2 }
                },
                StageAssignment {
                    device: [2; 32],
                    range: LayerRange { first: 2, end: 4 }
                }
            ]
        );
        assert!(assign_ranges(&[22, 31], &devices).is_err());
        assert!(assign_ranges(&[1], &[devices[0].clone(), devices[0].clone()]).is_err());
        assert_eq!(
            layer_resident_bytes(&tiny_config(), WeightFormat::F32).unwrap(),
            2880
        );
        let devices = [
            StageCapacity {
                device: [1; 32],
                layer_bytes: 1,
            },
            StageCapacity {
                device: [2; 32],
                layer_bytes: 20,
            },
        ];
        assert_eq!(
            assign_ranges(&[10, 10], &devices).unwrap()[0].device,
            [2; 32]
        );
    }

    #[test]
    fn hybrid_admission_covers_a_dense_mlp_larger_than_the_expert_bank() {
        let mut dense = tiny_config();
        dense.intermediate_size = 4096;
        let baseline = layer_resident_bytes(&dense, WeightFormat::F32).unwrap();
        let mut hybrid = dense;
        hybrid.moe = Some(super::super::config::MoeConfig {
            num_experts: 1,
            num_experts_per_tok: 1,
            moe_intermediate_size: 1,
            shared_expert_intermediate_size: 1,
            norm_topk_prob: false,
            decoder_sparse_step: 2,
            mlp_only_layers: vec![],
        });
        assert!(layer_resident_bytes(&hybrid, WeightFormat::F32).unwrap() >= baseline);
    }
}


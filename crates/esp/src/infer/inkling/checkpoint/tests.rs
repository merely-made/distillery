// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeMap;
use std::path::Path;

use safetensors::tensor::{Dtype, TensorView};

use super::super::config::tests::REAL;
use super::super::names::{ExpertFormat, FloatType, Table, expected};
use super::*;

/// The published config shrunk: 18 layers (loop 6..12), 4 experts, width 64.
pub(crate) fn tiny_config() -> InklingConfig {
    let mut c: serde_json::Value = serde_json::from_slice(REAL).unwrap();
    c["eos_token_id"] = 3.into();
    // The published head does not fit the shrunk model.
    c.as_object_mut().unwrap().remove("mtp_config");
    let t = &mut c["text_config"];
    for (key, value) in [
        ("hidden_size", 64),
        ("num_hidden_layers", 18),
        ("vocab_size", 40),
        ("unpadded_vocab_size", 37),
        ("num_attention_heads", 4),
        ("num_key_value_heads", 2),
        ("head_dim", 8),
        ("swa_num_attention_heads", 4),
        ("swa_num_key_value_heads", 2),
        ("swa_head_dim", 8),
        ("sliding_window_size", 16),
        ("d_rel", 4),
        ("rel_extent", 16),
        ("n_routed_experts", 4),
        ("num_experts_per_tok", 2),
        ("intermediate_size", 32),
    ] {
        t[key] = value.into();
    }
    t["local_layer_ids"] = (0..18).filter(|i| (i + 1) % 6 != 0).collect::<Vec<_>>().into();
    t["loop_config"]["core_end"] = 12.into();
    t["loop_config"]["gate_rank"] = 4.into();
    let v = &mut c["vision_config"];
    for (key, value) in [
        ("text_hidden_size", 64),
        ("hidden_size", 16),
        ("num_hidden_layers", 1),
        ("num_attention_heads", 2),
        ("native_patch_size", 2),
        ("projection_hidden_dim", 32),
        ("posemb_grid_size", 2),
    ] {
        v[key] = value.into();
    }
    InklingConfig::from_json_bytes(&serde_json::to_vec(&c).unwrap()).unwrap()
}

/// Layers 0..6 NVFP4, 6..12 MXFP8, then one of each float type.
pub(crate) fn formats() -> Vec<ExpertFormat> {
    (0..18)
        .map(|layer| match layer {
            0..6 => ExpertFormat::Nvfp4,
            6..12 => ExpertFormat::Mxfp8,
            12..15 => ExpertFormat::Float(FloatType::Bf16),
            _ => ExpertFormat::Float(FloatType::F32),
        })
        .collect()
}

/// Zeroed data for `table`, with every NVFP4 factor made 2 / 1.
pub(crate) fn data(table: &Table) -> BTreeMap<String, Vec<u8>> {
    table
        .iter()
        .map(|(name, (dtype, shape))| {
            let count: usize = shape.iter().product();
            let bytes = if name.ends_with("_amax") {
                2f32.to_le_bytes().repeat(count)
            } else if name.ends_with("_outer_scale_denominator") {
                1f32.to_le_bytes().to_vec()
            } else {
                vec![0; count * dtype.bitsize() / 8]
            };
            (name.clone(), bytes)
        })
        .collect()
}

pub(crate) fn write(directory: &Path, table: &Table, data: &BTreeMap<String, Vec<u8>>) {
    let views: Vec<(&str, TensorView)> = table
        .iter()
        .map(|(name, (dtype, shape))| {
            (name.as_str(), TensorView::new(*dtype, shape.clone(), &data[name]).unwrap())
        })
        .collect();
    std::fs::write(directory.join("weights.safetensors"), safetensors::serialize(views, None).unwrap()).unwrap();
    let map: BTreeMap<&str, &str> = table.keys().map(|name| (name.as_str(), "weights.safetensors")).collect();
    std::fs::write(directory.join(INDEX), serde_json::json!({ "weight_map": map }).to_string()).unwrap();
}

fn refusal(table: &Table, data: &BTreeMap<String, Vec<u8>>) -> String {
    let directory = tempfile::tempdir().unwrap();
    write(directory.path(), table, data);
    match Checkpoint::open(directory.path(), &tiny_config()) {
        Ok(_) => panic!("accepted"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn a_checkpoint_opens_and_each_expert_format_decodes() {
    let config = tiny_config();
    let table = expected(&config, &formats());
    let mut data = data(&table);
    let experts = |layer: usize, name: &str| format!("model.llm.layers.{layer}.mlp.experts.{name}");
    // w13 is 64 rows of 64 columns an expert; w2 is 64 rows of 32.
    // NVFP4, layer 0, expert 1: stored row 1 (up row 0) starts 1.5, -6.
    let codes = data.get_mut(&experts(0, "w13_weight")).unwrap();
    codes[64 * 32 + 32] = 0x03 | (0x0F << 4);
    data.get_mut(&experts(0, "w13_weight_scale")).unwrap()[64 * 4 + 4] = 0x38; // 1.0
    // MXFP8, layer 6, expert 2: w2's last value is -1.125 x 2^3.
    *data.get_mut(&experts(6, "w2_weight")).unwrap().last_mut().unwrap() = 0xB9;
    *data.get_mut(&experts(6, "w2_weight_scale")).unwrap().last_mut().unwrap() = 130;
    data.get_mut(&experts(6, "w2_weight")).unwrap().truncate(4 * 64 * 32);
    // Floats, expert 3: stored row 2 (gate row 1) starts 0.75.
    let at = 3 * 64 * 64 + 2 * 64;
    data.get_mut(&experts(12, "w13_weight")).unwrap()[at * 2..][..2]
        .copy_from_slice(&half::bf16::from_f32(0.75).to_le_bytes());
    data.get_mut(&experts(15, "w13_weight")).unwrap()[at * 4..][..4].copy_from_slice(&0.75f32.to_le_bytes());
    data.get_mut("model.llm.unembed.weight").unwrap()[36 * 64 * 2..][..2]
        .copy_from_slice(&half::bf16::from_f32(-2.0).to_le_bytes());

    let directory = tempfile::tempdir().unwrap();
    write(directory.path(), &table, &data);
    let mut checkpoint = Checkpoint::open(directory.path(), &config).unwrap();
    assert_eq!(checkpoint.tensors().count(), table.len());
    assert_eq!(checkpoint.expert_format(6), Some(ExpertFormat::Mxfp8));

    let expert = checkpoint.expert(0, 1).unwrap();
    assert_eq!((expert.gate_up.len(), expert.down.len()), (64 * 64, 64 * 32));
    // Up row 0 is row 32 after the gate rows; the factor is 2.
    assert_eq!(&expert.gate_up[32 * 64..][..3], [3.0, -12.0, 0.0]);
    assert!(checkpoint.expert(0, 0).unwrap().gate_up.iter().all(|&v| v == 0.0));
    assert_eq!(checkpoint.expert(6, 3).unwrap().down.last(), Some(&-9.0));
    for layer in [12, 15] {
        let expert = checkpoint.expert(layer, 3).unwrap();
        assert_eq!((expert.gate_up[64], expert.gate_up[0]), (0.75, 0.0), "layer {layer}");
    }
    assert!(checkpoint.expert(0, 4).is_err() && checkpoint.expert(18, 0).is_err());

    // The output embedding without its three padding rows.
    let rows = checkpoint.read_rows_f32("model.llm.unembed.weight", 0, 37).unwrap();
    assert_eq!((rows.len(), rows[36 * 64]), (37 * 64, -2.0));
    assert!(checkpoint.read_rows_f32("model.llm.unembed.weight", 38, 3).is_err());
    assert_eq!(checkpoint.read_f32("model.llm.norm.weight", 1 << 20).unwrap().len(), 64);
    assert!(checkpoint.read_f32("model.llm.embed.weight", 16).is_err(), "over the byte limit");
    assert!(checkpoint.read_f32("model.llm.missing", 1 << 20).is_err());
    assert!(checkpoint.bytes_read() > 0);
}

#[test]
fn a_checkpoint_that_differs_from_the_config_is_refused_by_name() {
    let config = tiny_config();
    let table = expected(&config, &formats());
    let good = data(&table);

    let mut extra = table.clone();
    extra.insert("model.llm.rope.inv_freq".into(), (Dtype::F32, vec![4]));
    let mut bytes = good.clone();
    bytes.insert("model.llm.rope.inv_freq".into(), vec![0; 16]);
    assert!(refusal(&extra, &bytes).contains("unexpected tensor model.llm.rope.inv_freq"));

    let mut missing = table.clone();
    missing.remove("model.llm.layers.7.controllers.k.gain_weight");
    assert!(refusal(&missing, &good).contains("missing tensor model.llm.layers.7.controllers.k.gain_weight"));

    // A sliding layer's query tensor given a full layer's three rows.
    let mut shaped = table.clone();
    shaped.insert("model.llm.attn_res.attn_queries.0".into(), (Dtype::F32, vec![3, 64]));
    let mut bytes = good.clone();
    bytes.insert("model.llm.attn_res.attn_queries.0".into(), vec![0; 3 * 64 * 4]);
    assert!(refusal(&shaped, &bytes).contains("attn_queries.0 is F32 [3, 64], expected F32 [64]"));

    let mut typed = table.clone();
    typed.insert("model.llm.layers.2.mlp.experts.w13_weight".into(), (Dtype::I8, vec![4, 64, 32]));
    assert!(refusal(&typed, &good).contains("w13_weight is stored as I8"));

    // An NVFP4 layer without its factor is not a float layer.
    let mut partial = table.clone();
    partial.remove("model.llm.layers.2.mlp.experts.w2_weight_amax");
    assert!(refusal(&partial, &good).contains("missing tensor"));

    let mut nan = good.clone();
    nan.get_mut("model.llm.layers.0.mlp.experts.w13_weight_scale").unwrap()[0] = 0x7F;
    let directory = tempfile::tempdir().unwrap();
    write(directory.path(), &table, &nan);
    let mut checkpoint = Checkpoint::open(directory.path(), &config).unwrap();
    assert!(checkpoint.expert(0, 0).unwrap_err().to_string().contains("non-finite"));
}

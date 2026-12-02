// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The published Inkling 2 Mini checkpoint read beside the reference
//! (inkling-body P1). The fixture is made by `reference_inkling.py`.
//!
//! `ESP_INKLING_DIR=/path/to/Inkling-2-Mini cargo test --release -p esp --features inkling --test inkling_checkpoint -- --ignored --nocapture`

use std::path::PathBuf;
use std::time::Instant;

use esp::infer::inkling::{Checkpoint, InklingConfig};
use sha2::{Digest, Sha256};

fn hex(digest: impl AsRef<[u8]>) -> String {
    digest.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

/// The hash of `values` rounded to bf16, as the reference stores them.
fn bf16_sha256(values: &[f32]) -> String {
    let mut digest = Sha256::new();
    for chunk in values.chunks(1 << 16) {
        let bytes: Vec<u8> = chunk.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
        digest.update(&bytes);
    }
    hex(digest.finalize())
}

fn open() -> (PathBuf, serde_json::Value, Checkpoint) {
    let directory = PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR must be set"));
    let reference: serde_json::Value =
        serde_json::from_slice(include_bytes!("inkling2_mini_reference.json")).unwrap();
    let config_bytes = std::fs::read(directory.join("config.json")).unwrap();
    assert_eq!(hex(Sha256::digest(&config_bytes)), reference["artifacts"]["config.json"]);
    let config = InklingConfig::from_json_bytes(&config_bytes).unwrap();
    let checkpoint = Checkpoint::open(&directory, &config).unwrap();
    (directory, reference, checkpoint)
}

#[test]
#[ignore = "needs ESP_INKLING_DIR"]
fn the_published_checkpoint_reads_as_the_reference_reads_it() {
    let (directory, reference, mut checkpoint) = open();
    assert_eq!(checkpoint.tensors().count() as u64, reference["tensors"].as_u64().unwrap());

    // Experts: the reference's own decoding, bit for bit once rounded to bf16.
    for sample in reference["experts"].as_array().unwrap() {
        let (layer, index) = (sample["layer"].as_u64().unwrap() as usize, sample["expert"].as_u64().unwrap() as usize);
        let expert = checkpoint.expert(layer, index).unwrap();
        for (name, values) in [("w13_weight", &expert.gate_up), ("w2_weight", &expert.down)] {
            let expected = &sample[name];
            let first: Vec<f64> = values[..8].iter().map(|&v| f64::from(half::bf16::from_f32(v).to_f32())).collect();
            assert_eq!(serde_json::json!(first), expected["first"], "layer {layer} expert {index} {name}");
            assert_eq!(bf16_sha256(values), expected["bf16_sha256"], "layer {layer} expert {index} {name}");
        }
        println!("layer {layer} expert {index} ({:?}): identical", checkpoint.expert_format(layer).unwrap());
    }

    // The tokenizer file loads here and encodes and decodes as the reference.
    let tokenizer_bytes = std::fs::read(directory.join("tokenizer.json")).unwrap();
    assert_eq!(hex(Sha256::digest(&tokenizer_bytes)), reference["artifacts"]["tokenizer.json"]);
    let tokenizer = tokenizers::Tokenizer::from_bytes(&tokenizer_bytes).unwrap();
    let mut tokens = 0;
    for row in reference["texts"].as_array().unwrap() {
        let text = row["text"].as_str().unwrap();
        let encoding = tokenizer.encode(text, false).unwrap();
        assert_eq!(serde_json::json!(encoding.get_ids()), row["ids"], "ids of {text:?}");
        assert_eq!(tokenizer.decode(encoding.get_ids(), false).unwrap(), row["decoded"], "decoding of {text:?}");
        tokens += encoding.get_ids().len();
    }
    println!("tokenizer: {} texts, {tokens} tokens, identical", reference["texts"].as_array().unwrap().len());
}

#[test]
#[ignore = "needs ESP_INKLING_DIR; reads all 19.5 GB"]
fn every_tensor_of_the_published_checkpoint_is_read() {
    let (directory, reference, mut checkpoint) = open();
    let started = Instant::now();
    let names: Vec<(String, bool)> = checkpoint
        .tensors()
        .filter(|(name, _, _)| !name.contains(".mlp.experts."))
        .map(|(name, _, _)| (name.to_owned(), true))
        .collect();
    let (mut tensors, mut values) = (0usize, 0u64);
    for (name, _) in &names {
        values += checkpoint.read_f32(name, 1 << 30).unwrap().len() as u64;
        tensors += 1;
    }
    let config = checkpoint.config().text_config.clone();
    for layer in 0..config.num_hidden_layers {
        for expert in 0..config.n_routed_experts {
            let weights = checkpoint.expert(layer, expert).unwrap();
            values += (weights.gate_up.len() + weights.down.len()) as u64;
        }
    }
    let expert_tensors = checkpoint.tensors().filter(|(name, _, _)| name.contains(".mlp.experts.")).count();
    assert_eq!((tensors + expert_tensors) as u64, reference["tensors"].as_u64().unwrap());
    let file = directory.join(reference["weight_file"].as_str().unwrap());
    // Each byte is read at least once: the per-layer NVFP4 denominator is
    // read once an expert, everything else exactly once.
    let length = std::fs::metadata(file).unwrap().len();
    assert!(checkpoint.bytes_read() >= length, "{} of {length} bytes read", checkpoint.bytes_read());
    println!(
        "{} tensors, {values} finite values, {} bytes read of {length}, {:.0} s",
        tensors + expert_tensors,
        checkpoint.bytes_read(),
        started.elapsed().as_secs_f64()
    );
}

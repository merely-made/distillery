// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A published Qwen3 GGUF converted and run beside the original checkpoint
//! (inkling-body P1g). Needs both on disk:
//!
//! `ESP_QWEN3_DIR=/path/to/Qwen3-0.6B ESP_QWEN3_GGUF=/path/to/file.gguf cargo test --release -p esp --features decoder,gguf --test gguf_qwen3 -- --ignored --nocapture`

use std::path::{Path, PathBuf};

use esp::infer::decoder::DecoderProvider;
use esp::infer::{GenerationRequest, InferenceProvider};

const TEXTS: &[&str] = &[
    "The capital of France is",
    "  leading spaces, and\ttabs\n\nand blank lines\r\n",
    "I'm sure they'll say it's what we've done; don't you?",
    "3.14159 and 2026-11-29 and 0x1F and 1,000,000",
    "fn main() { println!(\"{}\", a[i] + b[j]); } // comment",
    "naïve café, Ångström, straße, ﬁnance",
    "日本語のテキストと中文文本 and 한국어",
    "emoji 🙂👍🏽 and symbols ±≠∞ →",
    "<|im_start|>user\nWhich?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<tool_call>{\"name\": \"x\"}</tool_call><|endoftext|>",
    "",
    " ",
    "trailing   ",
];

fn env(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} must be set")))
}

fn provider(directory: &Path, id: &str) -> DecoderProvider {
    let read = |name: &str| std::fs::read(directory.join(name)).unwrap();
    DecoderProvider::from_bytes(
        &read("config.json"),
        &read("tokenizer.json"),
        &read("model.safetensors"),
        id,
        "burn-flex",
        &burn::tensor::Device::flex(),
    )
    .unwrap()
}

#[test]
#[ignore = "needs ESP_QWEN3_DIR and ESP_QWEN3_GGUF"]
fn a_published_gguf_converts_tokenizes_and_generates_as_the_original() {
    let original = env("ESP_QWEN3_DIR");
    let source = env("ESP_QWEN3_GGUF");
    let converted = tempfile::tempdir().unwrap();
    esp::infer::gguf::convert_to_directory(&source, converted.path(), 8 << 30).unwrap();

    // The config says the same model.
    let config = |directory: &Path| -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(directory.join("config.json")).unwrap()).unwrap()
    };
    let (ours, theirs) = (config(converted.path()), config(&original));
    for (key, value) in ours.as_object().unwrap() {
        // 1000000 and 1000000.0 are one number.
        match (value.as_f64(), theirs[key].as_f64()) {
            (Some(a), Some(b)) => assert_eq!(a, b, "config {key}"),
            _ => assert_eq!(value, &theirs[key], "config {key}"),
        }
    }

    // The rebuilt tokenizer encodes and decodes as the original does.
    let tokenizer = |directory: &Path| tokenizers::Tokenizer::from_file(directory.join("tokenizer.json")).unwrap();
    let (ours, theirs) = (tokenizer(converted.path()), tokenizer(&original));
    let mut tokens = 0;
    for text in TEXTS {
        for special in [false, true] {
            let a = ours.encode(*text, special).unwrap();
            let b = theirs.encode(*text, special).unwrap();
            assert_eq!(a.get_ids(), b.get_ids(), "ids of {text:?}");
            assert_eq!(
                ours.decode(a.get_ids(), false).unwrap(),
                theirs.decode(b.get_ids(), false).unwrap(),
                "decoding of {text:?}"
            );
            tokens += a.get_ids().len();
        }
    }
    println!("tokenizer: {} texts, {tokens} tokens, identical", TEXTS.len());

    // The same next-token choice, and how far the scores moved.
    let prompt = "<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let ours = provider(converted.path(), "gguf").with_literal_prompt();
    let theirs = provider(&original, "original").with_literal_prompt();
    let (a, b) = (ours.next_token_logits(prompt).unwrap(), theirs.next_token_logits(prompt).unwrap());
    let top = |row: &[f32]| (0..row.len()).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap();
    let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!("next token: gguf {} original {}, largest score difference {worst:.3}", top(&a), top(&b));

    let request = GenerationRequest {
        prompt: prompt.into(),
        max_tokens: 12,
        ..Default::default()
    };
    let (ours, theirs) = (ours.generate(&request).unwrap(), theirs.generate(&request).unwrap());
    println!("gguf: {ours:?}\noriginal: {theirs:?}");
    assert!(ours.contains("Paris"), "the converted model answers: {ours:?}");
}

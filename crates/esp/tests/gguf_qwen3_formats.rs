// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A published Qwen3 GGUF and the original checkpoint, each imported into one
//! of esp's executed layouts and run on the same device (inkling-body P1g).
//!
//! `ESP_QWEN3_DIR=/path/to/Qwen3-0.6B ESP_QWEN3_GGUF="a.gguf;b.gguf" cargo test --release -p esp --features decoder-flex,decoder-wgpu,model-session,gguf --test gguf_qwen3_formats -- --ignored --nocapture`
//!
//! `ESP_WEIGHT_FORMAT` (default `q4-block32`) and `ESP_WEIGHT_LOADER`
//! (default `burn-wgpu`, or `burn-flex`) choose the layout and the device.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use eidetic::typed::{TypedPayload, save_typed};
use esp::infer::decoder::streaming::StreamingOptions;
use esp::infer::decoder::{DecoderDevice, DecoderProvider, WeightFormat};
use esp::infer::layer_library::import_formatted_model;
use esp::infer::library::{InferenceModelRow, resolve_library_candidate};
use esp::infer::prompt::PromptTemplate;
use esp::infer::{GenerationRequest, InferenceProvider};

const QUESTIONS: &[&str] = &[
    "What is the capital of France? Answer in one word.",
    "What is 17 plus 25? Answer with the number only.",
    "Name the largest planet in the solar system.",
    "Write one short sentence about the sea.",
];

/// What one model said: per question the next-token scores and the text.
struct Run {
    name: String,
    scores: Vec<Vec<f32>>,
    texts: Vec<String>,
}

fn save<T: TypedPayload>(store: &mut dyn eidetic::Store, value: &T) -> eidetic::ManifestId {
    pollster::block_on(save_typed(
        store,
        value,
        vec![],
        eidetic::PrivacyClass::LocalOnly,
        eidetic::ProvenanceRecord::self_imported("local"),
        eidetic::TrustEnvelope::self_asserted(),
        eidetic::Timestamp::ZERO,
    ))
    .unwrap()
}

fn device(loader: &str) -> DecoderDevice {
    if loader == "burn-flex" {
        return DecoderDevice::flex();
    }
    assert_eq!(loader, "burn-wgpu");
    let kind = esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0;
    let facts = esp::infer::decoder::probe_gpu_adapter(kind.clone()).unwrap();
    assert!(facts.matched_requested_class, "no discrete GPU: {facts:?}");
    DecoderDevice::wgpu(kind)
}

/// Import `directory` in `format` to a library of its own and run it.
fn formatted(directory: &Path, name: &str, format: WeightFormat, loader: &str) -> Run {
    let work = tempfile::tempdir().unwrap();
    let store = Arc::new(Mutex::new(
        muniment::RedbBackend::open(work.path().join("library.redb")).unwrap(),
    ));
    let template =
        PromptTemplate::from_bytes(include_bytes!("../templates/qwen3-nonthinking-v1.json"))
            .unwrap();
    let row = {
        let mut store = store.lock().unwrap();
        let model = pollster::block_on(import_formatted_model(
            &mut *store,
            directory,
            name,
            "Apache-2.0",
            StreamingOptions::default(),
            format,
        ))
        .unwrap();
        let template = save(&mut *store, &template);
        save(&mut *store, &InferenceModelRow { model, template })
    };
    let device = device(loader);
    format.validate_device(&device).unwrap();
    let resolved =
        pollster::block_on(resolve_library_candidate(&mut *store.lock().unwrap(), row)).unwrap();
    let artifacts = resolved.layer_artifacts().unwrap();
    let source = move |index: usize, limit: usize| {
        pollster::block_on(artifacts[index].read(&mut *store.lock().unwrap(), limit))
    };
    let provider = resolved
        .load_with_layer_source(&device, loader, 16, Some(Box::new(source)))
        .unwrap();
    let mut run = Run { name: name.into(), scores: vec![], texts: vec![] };
    for question in QUESTIONS {
        let rendered = template.render(question, "").unwrap();
        run.scores.push(provider.bound().provider().next_token_logits(&rendered).unwrap());
        let request = GenerationRequest {
            prompt: (*question).into(),
            max_tokens: 16,
            ..Default::default()
        };
        run.texts.push(provider.generate(&request).unwrap());
    }
    drop(provider);
    device.sync().unwrap();
    run
}

/// The original at full precision on the CPU: what every layout departs from.
fn full_precision(directory: &Path) -> Run {
    let read = |name: &str| std::fs::read(directory.join(name)).unwrap();
    let provider = DecoderProvider::from_bytes(
        &read("config.json"),
        &read("tokenizer.json"),
        &read("model.safetensors"),
        "original",
        "burn-flex",
        &burn::tensor::Device::flex(),
    )
    .unwrap()
    .with_literal_prompt();
    let template =
        PromptTemplate::from_bytes(include_bytes!("../templates/qwen3-nonthinking-v1.json"))
            .unwrap();
    let mut run = Run { name: "original, full precision, CPU".into(), scores: vec![], texts: vec![] };
    for question in QUESTIONS {
        let rendered = template.render(question, "").unwrap();
        run.scores.push(provider.next_token_logits(&rendered).unwrap());
        let request = GenerationRequest {
            prompt: rendered,
            max_tokens: 16,
            ..Default::default()
        };
        run.texts.push(provider.generate(&request).unwrap());
    }
    run
}

fn top(row: &[f32]) -> usize {
    (0..row.len()).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap()
}

/// Same first token on how many questions, and the score distance.
fn compare(a: &Run, b: &Run) -> usize {
    let (mut same, mut worst, mut squares, mut count) = (0, 0f32, 0f64, 0usize);
    for (x, y) in a.scores.iter().zip(&b.scores) {
        assert!(x.iter().chain(y).all(|v| v.is_finite()));
        same += usize::from(top(x) == top(y));
        for (p, q) in x.iter().zip(y) {
            worst = worst.max((p - q).abs());
            squares += f64::from(p - q).powi(2);
            count += 1;
        }
    }
    println!(
        "{} vs {}: same first token {same}/{}, score rms {:.3}, largest {worst:.3}",
        a.name,
        b.name,
        a.scores.len(),
        (squares / count as f64).sqrt()
    );
    same
}

#[test]
#[ignore = "needs ESP_QWEN3_DIR and ESP_QWEN3_GGUF"]
fn a_converted_gguf_runs_in_an_executed_layout_as_the_original_does() {
    let env = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} must be set"));
    let original = PathBuf::from(env("ESP_QWEN3_DIR"));
    let format: WeightFormat = std::env::var("ESP_WEIGHT_FORMAT")
        .unwrap_or_else(|_| "q4-block32".into())
        .parse()
        .unwrap();
    let loader = std::env::var("ESP_WEIGHT_LOADER").unwrap_or_else(|_| "burn-wgpu".into());

    let reference = full_precision(&original);
    let ours = formatted(&original, "original", format, &loader);
    let mut runs = vec![];
    for source in env("ESP_QWEN3_GGUF").split(';') {
        let source = Path::new(source);
        let converted = tempfile::tempdir().unwrap();
        esp::infer::gguf::convert_to_directory(source, converted.path(), 8 << 30).unwrap();
        let name = source.file_stem().unwrap().to_string_lossy().into_owned();
        runs.push(formatted(converted.path(), &name, format, &loader));
    }

    println!("layout {} on {loader}", format.id());
    for run in std::iter::once(&reference).chain([&ours]).chain(&runs) {
        for (question, text) in QUESTIONS.iter().zip(&run.texts) {
            println!("  {}: {question:?} -> {text:?}", run.name);
        }
    }
    compare(&ours, &reference);
    for run in &runs {
        compare(run, &reference);
        compare(run, &ours);
        assert!(run.texts[0].contains("Paris"), "{} answers {:?}", run.name, run.texts[0]);
    }
}

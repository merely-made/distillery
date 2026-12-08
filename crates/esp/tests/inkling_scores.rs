// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The published Inkling 2 Mini checkpoint beside the reference on fixed
//! prompts (inkling-body P2, D15). `reference_inkling_scores.py` makes the
//! fixture by running the reference in float32.
//!
//! `ESP_INKLING_DIR=/path/to/Inkling-2-Mini cargo test --release -p esp --features inkling,decoder-flex --test inkling_scores -- --ignored --nocapture`
//!
//! `ESP_INKLING_EXPERT_CACHE_GB` sets how many gigabytes of experts stay in
//! memory (8 by default on the CPU, beside the 8 GB of other weights; 3 on
//! the GPU). `ESP_INKLING_DEVICE=gpu` runs on the discrete GPU with the GPU
//! settings (feature `decoder-wgpu`): half-float ordinary weights, experts as
//! stored. `ESP_INKLING_HOST_CACHE_GB` sets the host tier of built experts on
//! the GPU (0 by default, off).

use std::path::PathBuf;
use std::time::Instant;

#[cfg(feature = "decoder-wgpu")]
use burn::tensor::{Device, Int, Tensor, TensorData};
use esp::infer::decoder::Body;
use esp::infer::inkling::{Checkpoint, InklingConfig, InklingModel, InklingSettings};
use serde::Deserialize;

/// Measured 3.8e-5 at most (inkling-body F15); scores are capped at 30.
const TOLERANCE: f32 = 1e-3;

#[derive(Deserialize)]
struct Row {
    top_ids: Vec<usize>,
    top_scores: Vec<f32>,
    sampled: Vec<f32>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<i64>,
    prompt: Vec<Row>,
    continuation: Vec<i64>,
    continuation_text: String,
    steps: Vec<Row>,
    routing_margin: f32,
    choice_margin: f32,
}

#[derive(Deserialize)]
struct Reference {
    sampled_columns: Vec<usize>,
    cases: Vec<Case>,
}

/// How far `ours` is from the reference's row at the columns it recorded.
fn apart(ours: &[f32], theirs: &Row, sampled: &[usize]) -> f32 {
    let top = theirs.top_ids.iter().zip(&theirs.top_scores);
    let fixed = sampled.iter().zip(&theirs.sampled);
    top.chain(fixed).map(|(&column, score)| (ours[column] - score).abs()).fold(0.0, f32::max)
}

fn best(row: &[f32]) -> i64 {
    let mut best = 0;
    for (index, score) in row.iter().enumerate() {
        if *score > row[best] {
            best = index;
        }
    }
    best as i64
}

#[cfg(feature = "decoder-wgpu")]
fn gpu_device() -> Device {
    Device::wgpu(esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0)
}

#[cfg(not(feature = "decoder-wgpu"))]
fn gpu_device() -> Device {
    panic!("ESP_INKLING_DEVICE=gpu needs feature decoder-wgpu")
}

#[test]
#[ignore = "needs ESP_INKLING_DIR, 16 GB of memory and several minutes"]
fn the_published_checkpoint_scores_as_the_reference_scores_it() {
    let directory = PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR must be set"));
    let reference: Reference = serde_json::from_slice(include_bytes!("inkling2_mini_scores.json")).unwrap();
    let gpu = match std::env::var("ESP_INKLING_DEVICE").as_deref() {
        Ok("gpu") => true,
        Ok("cpu") | Err(_) => false,
        Ok(other) => panic!("ESP_INKLING_DEVICE is cpu or gpu, not {other}"),
    };
    let gigabytes: usize = std::env::var("ESP_INKLING_EXPERT_CACHE_GB")
        .map_or(if gpu { 3 } else { 8 }, |value| value.parse().expect("a whole number"));
    let host_gigabytes: usize =
        std::env::var("ESP_INKLING_HOST_CACHE_GB").map_or(0, |value| value.parse().expect("a whole number"));
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    let checkpoint = Checkpoint::open(&directory, &config).unwrap();
    let device = if gpu { gpu_device() } else { Device::flex() };
    let started = Instant::now();
    let settings = if gpu {
        InklingSettings::gpu(gigabytes << 30, host_gigabytes << 30)
    } else {
        InklingSettings { expert_cache_bytes: gigabytes << 30, ..InklingSettings::default() }
    };
    println!("device {}, {gigabytes} GiB of experts, {settings:?}", if gpu { "gpu" } else { "cpu" });
    let model = InklingModel::load(checkpoint, &settings, &device).unwrap();
    println!("loaded in {:.0} s", started.elapsed().as_secs_f64());

    let (mut worst, mut same) = (0f32, true);
    for case in &reference.cases {
        let started = Instant::now();
        let mut state = model.new_state();
        let ids = Tensor::<1, Int>::from_data(TensorData::new(case.ids.clone(), [case.ids.len()]), &device);
        let hidden = model.read_row(model.embed_row(ids), &mut state).unwrap();
        let scores = model.scores(hidden).into_data().try_to_vec::<f32>().unwrap();
        let rows: Vec<&[f32]> = scores.chunks(model.vocab_size()).collect();
        let prompt = rows
            .iter()
            .zip(&case.prompt)
            .map(|(ours, theirs)| apart(ours, theirs, &reference.sampled_columns))
            .fold(0.0, f32::max);
        let prompt_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        let (mut last, mut continuation, mut steps) = (rows[rows.len() - 1].to_vec(), Vec::new(), 0f32);
        for theirs in &case.steps {
            let token = best(&last);
            continuation.push(token);
            let input = Tensor::<2, Int>::from_data(TensorData::new(vec![token], [1, 1]), &device);
            last = model.read(input, &mut state).unwrap().into_data().try_to_vec::<f32>().unwrap();
            if continuation == case.continuation[..continuation.len()] {
                steps = steps.max(apart(&last, theirs, &reference.sampled_columns));
            }
        }
        println!(
            "{:?}\n  {} tokens, scores {prompt:.1e} apart, {prompt_seconds:.0} s; continuation {:?} {} \
             {steps:.1e} apart, {:.1} s a token; the reference's closest routing {:.1e}, closest choice {:.1e}",
            case.text,
            case.ids.len(),
            continuation,
            if continuation == case.continuation { "the same" } else { "DIFFERS" },
            started.elapsed().as_secs_f64() / case.steps.len() as f64,
            case.routing_margin,
            case.choice_margin,
        );
        println!("  the reference continued {:?}", case.continuation_text);
        worst = worst.max(prompt).max(steps);
        same &= continuation == case.continuation;
    }
    assert!(same, "a greedy continuation differs from the reference's");
    assert!(worst < TOLERANCE, "{worst}");
}

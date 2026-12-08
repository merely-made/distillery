// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The published Inkling 2 Mini checkpoint beside the reference on prompts
//! with images (inkling-body P4, D15, D28). `reference_inkling_image_scores.py`
//! makes the fixture: the reference's own processor builds each prompt, and the
//! images are stored as bytes.
//!
//! `ESP_INKLING_DIR=/path/to/Inkling-2-Mini cargo test --release -p esp --features inkling,decoder-flex --test inkling_image_scores -- --ignored --nocapture`
//!
//! `ESP_INKLING_DEVICE=cpu|gpu` and `ESP_INKLING_EXPERT_CACHE_GB` are as in
//! `inkling_scores`. The vision encoder runs on the CPU either way (D26).

use std::path::PathBuf;
use std::time::Instant;

#[cfg(feature = "decoder-wgpu")]
use burn::tensor::{Device, Int, Tensor, TensorData};
use esp::infer::decoder::Body;
use esp::infer::inkling::{Checkpoint, Image, InklingConfig, InklingModel, InklingSettings, PixelFormat};
use serde::Deserialize;

/// The text prompts' tolerance (inkling-body F15: 3.8e-5 measured there).
const TOLERANCE: f32 = 1e-3;

#[derive(Deserialize)]
struct Row {
    top_ids: Vec<usize>,
    top_scores: Vec<f32>,
    sampled: Vec<f32>,
}

#[derive(Deserialize)]
struct Picture {
    format: String,
    height: usize,
    width: usize,
    hex: String,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    ids: Vec<i64>,
    images: Vec<Picture>,
    grid: Vec<[usize; 3]>,
    prompt: Vec<Row>,
    continuation: Vec<i64>,
    continuation_text: String,
    steps: Vec<Row>,
    routing_margin: f32,
    choice_margin: f32,
}

#[derive(Deserialize)]
struct Reference {
    image_token_id: i64,
    sampled_columns: Vec<usize>,
    cases: Vec<Case>,
}

fn image(picture: &Picture) -> Image {
    let format = match picture.format.as_str() {
        "rgb" => PixelFormat::Rgb,
        "rgba" => PixelFormat::Rgba,
        other => panic!("{other}"),
    };
    let bytes: Vec<u8> =
        (0..picture.hex.len() / 2).map(|at| u8::from_str_radix(&picture.hex[2 * at..2 * at + 2], 16).unwrap()).collect();
    Image::new(picture.width, picture.height, format, bytes).unwrap()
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
fn the_published_checkpoint_scores_prompts_with_images_as_the_reference_does() {
    let directory = PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR must be set"));
    let reference: Reference = serde_json::from_slice(include_bytes!("inkling2_mini_image_scores.json")).unwrap();
    let gpu = match std::env::var("ESP_INKLING_DEVICE").as_deref() {
        Ok("gpu") => true,
        Ok("cpu") | Err(_) => false,
        Ok(other) => panic!("ESP_INKLING_DEVICE is cpu or gpu, not {other}"),
    };
    let gigabytes: usize = std::env::var("ESP_INKLING_EXPERT_CACHE_GB")
        .map_or(if gpu { 3 } else { 8 }, |value| value.parse().expect("a whole number"));
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    assert_eq!(config.image_token_id as i64, reference.image_token_id);
    let block = config.vision_config.block_size();
    let checkpoint = Checkpoint::open(&directory, &config).unwrap();
    let device = if gpu { gpu_device() } else { Device::flex() };
    let started = Instant::now();
    let settings = if gpu {
        InklingSettings::gpu(gigabytes << 30, 0)
    } else {
        InklingSettings { expert_cache_bytes: gigabytes << 30, ..InklingSettings::default() }
    };
    println!("device {}, {gigabytes} GiB of experts, {settings:?}", if gpu { "gpu" } else { "cpu" });
    let model = InklingModel::load(checkpoint, &settings, &device).unwrap();
    println!("loaded in {:.0} s", started.elapsed().as_secs_f64());

    let (mut worst, mut same) = (0f32, true);
    for case in &reference.cases {
        let images: Vec<Image> = case.images.iter().map(image).collect();
        let mut counts = Vec::new();
        for (image, grid) in images.iter().zip(&case.grid) {
            assert_eq!(image.grid(block), (grid[1], grid[2]), "{}: block grid", case.name);
            counts.push(model.image_tokens(image).unwrap());
        }
        assert_eq!(
            case.ids.iter().filter(|id| **id == reference.image_token_id).count(),
            counts.iter().sum::<usize>(),
            "{}: placeholders",
            case.name
        );

        // The encoder alone first, so its load and its time per image show.
        for (index, image) in images.iter().enumerate() {
            let started = Instant::now();
            model.image_rows(std::slice::from_ref(image)).unwrap();
            println!(
                "  image {index}: {}x{} {:?}, {} tokens, encoder {:.1} s",
                image.width(),
                image.height(),
                image.format(),
                counts[index],
                started.elapsed().as_secs_f64()
            );
        }

        let started = Instant::now();
        let mut state = model.new_state();
        let ids = Tensor::<1, Int>::from_data(TensorData::new(case.ids.clone(), [case.ids.len()]), &device);
        let input = model.embed_with_images(ids, &images).unwrap();
        let embedded = started.elapsed().as_secs_f64();
        let hidden = model.read_row(input, &mut state).unwrap();
        let scores = model.scores(hidden).into_data().try_to_vec::<f32>().unwrap();
        let rows: Vec<&[f32]> = scores.chunks(model.vocab_size()).collect();
        assert_eq!(rows.len(), case.prompt.len(), "{}: rows", case.name);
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
            "{}: {} tokens ({counts:?} image tokens), scores {prompt:.1e} apart, embed {embedded:.1} s, \
             prompt {prompt_seconds:.0} s; continuation {:?} {} {steps:.1e} apart, {:.1} s a token; \
             the reference's closest routing {:.1e}, closest choice {:.1e}",
            case.name,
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

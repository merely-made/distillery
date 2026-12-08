// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Images through the Inkling body beside the reference on the small random
//! model (inkling-body P4, D15, D28). `reference_inkling_tiny_image.py` runs
//! the reference's own image processor, encoder and decoder on two generated
//! images (RGB, and RGBA with padding) placed in one prompt.

use std::path::PathBuf;

#[cfg(feature = "decoder-wgpu")]
use burn::tensor::{Device, Int, Tensor, TensorData};
use esp::infer::InferError;
use esp::infer::decoder::Body;
use esp::infer::inkling::{
    Checkpoint, Image, InklingConfig, InklingModel, InklingSettings, PixelFormat, VisionLoad, VisionPlacement,
};

/// The text fixture's tolerance on scores.
const TOLERANCE: f32 = 1e-4;
/// On the encoder's rows (order 1 in size); measured 8e-7.
const ROWS_TOLERANCE: f32 = 1e-5;

fn device() -> Device {
    match std::env::var("ESP_INKLING_DEVICE").as_deref() {
        #[cfg(feature = "decoder-wgpu")]
        Ok("gpu") => Device::wgpu(esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0),
        #[cfg(not(feature = "decoder-wgpu"))]
        Ok("gpu") => panic!("ESP_INKLING_DEVICE=gpu needs feature decoder-wgpu"),
        Ok("cpu") | Err(_) => Device::flex(),
        Ok(other) => panic!("ESP_INKLING_DEVICE is cpu or gpu, not {other}"),
    }
}

fn settings(cache_bytes: usize) -> InklingSettings {
    match std::env::var("ESP_INKLING_DEVICE").as_deref() {
        Ok("gpu") => InklingSettings::gpu(cache_bytes, cache_bytes),
        _ => InklingSettings { expert_cache_bytes: cache_bytes, ..InklingSettings::default() },
    }
}

struct Reference {
    json: serde_json::Value,
}

impl Reference {
    fn new() -> Self {
        Self { json: serde_json::from_slice(include_bytes!("fixtures/inkling_tiny/reference_image.json")).unwrap() }
    }

    fn get<T: serde::de::DeserializeOwned>(&self, key: &str) -> T {
        serde_json::from_value(self.json[key].clone()).unwrap()
    }

    fn images(&self) -> Vec<Image> {
        self.json["images"]
            .as_array()
            .unwrap()
            .iter()
            .map(|image| {
                let format = match image["format"].as_str().unwrap() {
                    "rgb" => PixelFormat::Rgb,
                    "rgba" => PixelFormat::Rgba,
                    other => panic!("{other}"),
                };
                let bytes: Vec<u8> = serde_json::from_value(image["bytes"].clone()).unwrap();
                let side = |key: &str| image[key].as_u64().unwrap() as usize;
                Image::new(side("width"), side("height"), format, bytes).unwrap()
            })
            .collect()
    }
}

/// The text fixture's config plus the image placeholder id the reference was
/// given (the tiny config has none).
fn config(reference: &Reference) -> InklingConfig {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling_tiny");
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    config["image_token_id"] = reference.json["image_token_id"].clone();
    InklingConfig::from_json_bytes(&serde_json::to_vec(&config).unwrap()).unwrap()
}

fn model(reference: &Reference, settings: &InklingSettings) -> InklingModel {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling_tiny");
    let config = config(reference);
    InklingModel::load(Checkpoint::open(&directory, &config).unwrap(), settings, &device()).unwrap()
}

fn ids(tokens: &[i64]) -> Tensor<1, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [tokens.len()]), &device())
}

fn flat<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().unwrap()
}

fn rows(scores: Tensor<2>) -> Vec<Vec<f32>> {
    let [_, width] = scores.dims();
    flat(scores).chunks(width).map(<[f32]>::to_vec).collect()
}

fn apart(ours: &[f32], theirs: &[f32]) -> f32 {
    assert_eq!(ours.len(), theirs.len());
    ours.iter().zip(theirs).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn table_apart(ours: &[Vec<f32>], theirs: &[Vec<f32>]) -> f32 {
    assert_eq!(ours.len(), theirs.len());
    ours.iter().zip(theirs).map(|(a, b)| apart(a, b)).fold(0.0, f32::max)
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

#[test]
fn preprocessing_equals_the_reference_processor_bit_for_bit() {
    let reference = Reference::new();
    let config = config(&reference);
    let block = config.vision_config.block_size();
    assert_eq!(block, reference.get::<usize>("block"));
    let grid: Vec<[usize; 3]> = reference.get("grid");
    let mut ours = Vec::new();
    for (image, grid) in reference.images().iter().zip(&grid) {
        let blocks = image.blocks(block);
        assert_eq!([1, blocks.rows, blocks.columns], *grid);
        assert_eq!(image.tokens(block), blocks.rows * blocks.columns);
        ours.extend(blocks.values);
    }
    let theirs: Vec<f32> = reference.get("pixel_values");
    assert_eq!(ours.len(), theirs.len());
    let wrong = ours.iter().zip(&theirs).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    println!("pixel blocks: {} values, {wrong} differ in bits", ours.len());
    assert_eq!(wrong, 0);
}

#[test]
fn the_encoder_rows_match_the_reference() {
    let reference = Reference::new();
    let model = model(&reference, &settings(0));
    let images = reference.images();
    let theirs: Vec<Vec<Vec<f32>>> = reference.get("image_rows");
    let mut together = Vec::new();
    for (image, theirs) in images.iter().zip(&theirs) {
        let ours = rows(model.image_rows(std::slice::from_ref(image)).unwrap());
        let difference = table_apart(&ours, theirs);
        println!("encoder rows, {} tokens: {difference:e} from the reference", ours.len());
        assert!(difference < ROWS_TOLERANCE, "{difference}");
        together.extend(ours);
    }
    // Both in one call give the same rows in order.
    let both = rows(model.image_rows(&images).unwrap());
    assert_eq!(both, together);
}

/// Chunked attention, the other placements and the other load times change no
/// number.
#[test]
fn settings_that_move_the_encoder_do_not_change_its_rows() {
    let reference = Reference::new();
    let images = reference.images();
    let base = flat(model(&reference, &settings(0)).image_rows(&images).unwrap());
    let variants = [
        InklingSettings { vision_score_bytes: 1, ..settings(0) },
        InklingSettings { vision_load: VisionLoad::AtOpen, ..settings(0) },
        InklingSettings { vision_load: VisionLoad::EveryImage, ..settings(0) },
        InklingSettings { vision: VisionPlacement::Body, ..settings(0) },
    ];
    for (index, variant) in variants.iter().enumerate() {
        let difference = apart(&flat(model(&reference, variant).image_rows(&images).unwrap()), &base);
        println!("variant {index}: {difference:e} from the default");
        assert!(difference < 1e-5, "variant {index}: {difference}");
    }
}

#[test]
fn a_whole_prompt_with_images_scores_as_the_reference_scores_it() {
    let reference = Reference::new();
    let model = model(&reference, &settings(InklingSettings::default().expert_cache_bytes));
    let prompt: Vec<i64> = reference.get("prompt");
    let mut state = model.new_state();
    let input = model.embed_with_images(ids(&prompt), &reference.images()).unwrap();
    let hidden = model.read_row(input, &mut state).unwrap();
    let difference = table_apart(&rows(model.scores(hidden)), &reference.get::<Vec<Vec<f32>>>("prompt_logits"));
    println!("whole prompt with images: {difference:e} from the reference");
    assert!(difference < TOLERANCE, "{difference}");
    assert_eq!(model.position(&state), prompt.len());
}

#[test]
fn a_cached_greedy_continuation_after_images_matches_token_for_token() {
    let reference = Reference::new();
    let model = model(&reference, &settings(0));
    let prompt: Vec<i64> = reference.get("prompt");
    let (continuation, theirs): (Vec<i64>, Vec<Vec<f32>>) =
        (reference.get("continuation"), reference.get("continuation_logits"));
    let input = model.embed_with_images(ids(&prompt), &reference.images()).unwrap();
    let mut state = model.new_state();
    let mut ours = Vec::new();
    let mut at = 0;
    for piece in [1, 2, 5, 17, prompt.len() - 25] {
        let hidden = model.read_row(input.clone().slice([at..at + piece, 0..input.dims()[1]]), &mut state).unwrap();
        ours.extend(rows(model.scores(hidden)));
        at += piece;
    }
    assert_eq!(at, prompt.len());
    let difference = table_apart(&ours, &reference.get::<Vec<Vec<f32>>>("prompt_logits"));
    println!("prompt with images in pieces: {difference:e} from the reference");
    assert!(difference < TOLERANCE, "{difference}");

    let (mut last, mut chosen, mut scores) = (ours.pop().unwrap(), Vec::new(), Vec::new());
    for _ in 0..continuation.len() {
        let token = best(&last);
        chosen.push(token);
        let input = Tensor::<2, Int>::from_data(TensorData::new(vec![token], [1, 1]), &device());
        last = flat(model.read(input, &mut state).unwrap());
        scores.push(last.clone());
    }
    assert_eq!(chosen, continuation);
    let difference = table_apart(&scores, &theirs);
    println!("continuation: {difference:e} from the reference");
    assert!(difference < TOLERANCE, "{difference}");
}

fn refused(result: Result<Tensor<2>, InferError>) -> String {
    match result {
        Ok(_) => panic!("accepted"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn a_prompt_without_images_embeds_as_before() {
    let reference = Reference::new();
    let model = model(&reference, &settings(0));
    let text = [1, 2, 3, 4];
    let plain = flat(model.embed_row(ids(&text)));
    assert_eq!(flat(model.embed_with_images(ids(&text), &[]).unwrap()), plain);
}

#[test]
fn bad_images_and_mismatched_placeholders_are_refused() {
    let reference = Reference::new();
    let images = reference.images();
    let prompt: Vec<i64> = reference.get("prompt");
    let token: i64 = reference.get("image_token_id");

    // The byte count is checked at construction.
    assert!(Image::new(3, 3, PixelFormat::Rgb, vec![0; 26]).is_err());
    assert!(Image::new(3, 3, PixelFormat::Rgba, vec![0; 27]).is_err());

    // Over the limit: the first image takes 15 tokens, the second 6.
    let limited = InklingSettings { max_image_tokens: 14, ..settings(0) };
    let model_limited = model(&reference, &limited);
    let message = refused(model_limited.embed_with_images(ids(&prompt), &images));
    assert!(message.contains("15 image tokens") && message.contains("limit of 14"), "{message}");
    assert!(message.contains("max_image_tokens"), "{message}");
    assert_eq!(model_limited.image_tokens(&images[1]).unwrap(), 6);
    assert!(model_limited.image_tokens(&images[0]).is_err());

    // Placeholders and images must agree: too many, too few, none, no images.
    let model = model(&reference, &settings(0));
    let mut more = prompt.clone();
    more.push(token);
    let message = refused(model.embed_with_images(ids(&more), &images));
    assert!(message.contains("22 placeholders") && message.contains("21 image tokens"), "{message}");
    refused(model.embed_with_images(ids(&prompt), &images[..1]));
    refused(model.embed_with_images(ids(&prompt), &[]));
    refused(model.embed_with_images(ids(&[1, 2, 3]), &images[1..]));

    // The encoder off.
    let off = InklingSettings { vision: VisionPlacement::Off, ..settings(0) };
    let message = refused(self::model(&reference, &off).embed_with_images(ids(&prompt), &images));
    assert!(message.contains("vision encoder is off"), "{message}");
}

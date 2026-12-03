// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Images through the provider on the small Inkling model (inkling-body P4,
//! D25, D30, D32, D34): a request with pixels runs, a record keeps size and
//! hash, and a resume or replay needs matching pixels back. The reference's
//! greedy continuation is in `fixtures/inkling_tiny/reference_image.json`.

use std::cell::Cell;
use std::ops::ControlFlow;
use std::path::PathBuf;

use burn::tensor::Device;
use esp::infer::decoder::DecoderProvider;
use esp::infer::inkling::{Checkpoint, Image, InklingConfig, InklingModel, InklingSettings, PixelFormat};
use esp::infer::{GenerationRequest, InferError, InferenceProvider};
use tokenizers::Tokenizer;

/// The reference's prompt with each image's run of placeholders (`t36`) as one.
const PROMPT: &str = "t13 t23 t0 t32 t7 t1 t11 t5 t36 t35 t0 t20 t21 t28 t36 t35 t13 t0 t30 t33 t2 t16";

fn reference() -> serde_json::Value {
    serde_json::from_slice(include_bytes!("fixtures/inkling_tiny/reference_image.json")).unwrap()
}

fn images() -> Vec<Image> {
    reference()["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|image| {
            let format = if image["format"] == "rgb" { PixelFormat::Rgb } else { PixelFormat::Rgba };
            let bytes: Vec<u8> = serde_json::from_value(image["bytes"].clone()).unwrap();
            let side = |key: &str| image[key].as_u64().unwrap() as usize;
            Image::new(side("width"), side("height"), format, bytes).unwrap()
        })
        .collect()
}

fn continuation() -> Vec<u32> {
    serde_json::from_value(reference()["continuation"].clone()).unwrap()
}

/// Words `t0` to `t36`; `t36` is the placeholder.
fn tokenizer() -> Tokenizer {
    let vocab: Vec<String> = (0..37).map(|i| format!("\"t{i}\": {i}")).collect();
    let json = format!(
        r#"{{"version": "1.0", "pre_tokenizer": {{"type": "Whitespace"}},
            "model": {{"type": "WordLevel", "vocab": {{{}}}, "unk_token": "t0"}}}}"#,
        vocab.join(", ")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn provider() -> DecoderProvider<InklingModel> {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling_tiny");
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    config["image_token_id"] = reference()["image_token_id"].clone();
    let config = InklingConfig::from_json_bytes(&serde_json::to_vec(&config).unwrap()).unwrap();
    let checkpoint = Checkpoint::open(&directory, &config).unwrap();
    let settings = InklingSettings { expert_cache_bytes: 64 << 20, ..InklingSettings::default() };
    let model = InklingModel::load(checkpoint, &settings, &Device::flex()).unwrap();
    DecoderProvider::from_parts(model, tokenizer(), "inkling-tiny", "burn-flex")
}

fn request(images: Vec<Image>, temperature: f32) -> GenerationRequest {
    GenerationRequest {
        prompt: PROMPT.into(),
        max_tokens: 12,
        temperature,
        top_p: (temperature > 0.0).then_some(0.95),
        seed: (temperature > 0.0).then_some(7),
        images,
        ..Default::default()
    }
}

fn run(provider: &DecoderProvider<InklingModel>, request: &GenerationRequest) -> Result<Vec<u32>, InferError> {
    provider.generate_checkpointed(request, None, &mut |_| Ok(()), &mut || false).map(|cp| cp.token_ids.clone())
}

fn message(error: InferError) -> String {
    error.to_string()
}

#[test]
fn a_request_with_images_generates_the_references_greedy_continuation() {
    let provider = provider();
    let request = request(images(), 0.0);
    assert_eq!(run(&provider, &request).unwrap(), continuation());
    let mut seen = Vec::new();
    let streamed = provider
        .generate_streaming_observed(&request, &mut |_| ControlFlow::Continue(()), &mut |id| seen.push(id))
        .unwrap();
    assert_eq!(streamed.token_ids, continuation());
    let logits = provider.next_token_logits_with_images(PROMPT, &images()).unwrap();
    let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
    assert_eq!(best as u32, continuation()[0]);
}

#[test]
fn every_pause_boundary_rebuilds_the_same_stream_with_images() {
    let provider = provider();
    for temperature in [0.0, 0.85] {
        let request = request(images(), temperature);
        let whole = provider.generate_checkpointed(&request, None, &mut |_| Ok(()), &mut || false).unwrap();
        assert_eq!(whole.token_ids.len(), 12);
        for at in 0..12 {
            let n = Cell::new(0);
            let paused = provider
                .generate_checkpointed(
                    &request,
                    None,
                    &mut |cp| {
                        n.set(cp.token_ids.len());
                        Ok(())
                    },
                    &mut || n.get() >= at,
                )
                .unwrap();
            assert_eq!(paused.token_ids.len(), at);
            let resumed =
                provider.generate_checkpointed(&request, Some(&paused), &mut |_| Ok(()), &mut || false).unwrap();
            assert_eq!(resumed.token_ids, whole.token_ids, "boundary {at}, temperature {temperature}");
        }
        if temperature == 0.0 {
            assert_eq!(whole.token_ids, continuation());
        }
    }
}

#[test]
fn a_resume_without_the_matching_images_is_refused() {
    let provider = provider();
    let request = request(images(), 0.0);
    let paused = provider.generate_checkpointed(&request, None, &mut |_| Ok(()), &mut || true).unwrap();
    assert_eq!(paused.prompt_ids.len(), 41, "the record keeps the expanded ids");
    let resume = |supplied: &GenerationRequest| {
        provider.generate_checkpointed(supplied, Some(&paused), &mut |_| Ok(()), &mut || false).map(|cp| cp.token_ids.clone())
    };
    assert_eq!(resume(&request).unwrap(), continuation());

    let [first, second] = <[Image; 2]>::try_from(images()).unwrap();
    // The same size with one byte changed.
    let mut bytes = first.bytes().to_vec();
    bytes[0] ^= 1;
    let nudged = Image::new(first.width(), first.height(), first.format(), bytes).unwrap();
    // A different size.
    let wider = Image::new(21, 12, PixelFormat::Rgb, vec![9; 21 * 12 * 3]).unwrap();
    for supplied in [
        vec![nudged, second.clone()],
        vec![wider, second.clone()],
        vec![second.clone(), first.clone()],
        vec![first.clone()],
        vec![],
    ] {
        let error = message(resume(&self::request(supplied, 0.0)).unwrap_err());
        assert!(error.contains("differs from supplied request"), "{error}");
    }
    // Equal records without pixels: the record matches and the pixels are missing.
    let bare = self::request(images().iter().map(Image::record).collect(), 0.0);
    let error = message(resume(&bare).unwrap_err());
    assert!(error.contains("hold no pixels"), "{error}");
}

#[test]
fn a_checkpoint_written_as_json_holds_no_pixels_and_round_trips() {
    let provider = provider();
    let request = request(images(), 0.0);
    let paused = provider.generate_checkpointed(&request, None, &mut |_| Ok(()), &mut || true).unwrap();
    let json = serde_json::to_string(&paused).unwrap();
    // 21 + ... bytes of pixels would take over a kilobyte as numbers.
    assert!(json.len() < 4096, "{} bytes", json.len());
    let pixels = images()[0].bytes()[..16].iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    assert!(!json.contains(&pixels), "pixel bytes in the record");
    for image in images() {
        assert!(json.contains(&format!("{:?}", image.hash().iter().map(|b| format!("{b:02x}")).collect::<String>())));
    }
    let back: esp::infer::provider::GenerationCheckpoint = serde_json::from_str(&json).unwrap();
    assert_eq!(back, paused);
    assert!(back.request.images.iter().all(|image| !image.has_pixels()));
    let resumed = provider.generate_checkpointed(&request, Some(&back), &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!(resumed.token_ids, continuation());
}

#[test]
fn a_request_read_from_a_record_runs_only_after_matching_pixels_are_supplied() {
    let provider = provider();
    let original = request(images(), 0.0);
    let mut read: GenerationRequest = serde_json::from_str(&serde_json::to_string(&original).unwrap()).unwrap();
    assert_eq!(read, original, "equality is size, format and hash");
    let error = message(run(&provider, &read).unwrap_err());
    assert!(error.contains("hold no pixels"), "{error}");
    assert!(provider.generate(&read).is_err());

    let [first, second] = <[Image; 2]>::try_from(images()).unwrap();
    for wrong in [vec![second.clone(), first.clone()], vec![first.clone()], vec![first.record(), second.record()]] {
        assert!(read.supply_images(&wrong).is_err());
        assert!(read.images.iter().all(|image| !image.has_pixels()), "a refusal leaves the request as it was");
    }
    let mut bytes = first.bytes().to_vec();
    bytes[3] ^= 0x40;
    let nudged = Image::new(first.width(), first.height(), first.format(), bytes).unwrap();
    assert!(read.supply_images(&[nudged, second.clone()]).is_err());
    read.supply_images(&[first, second]).unwrap();
    assert_eq!(run(&provider, &read).unwrap(), continuation());
}

#[test]
fn placeholders_and_images_must_agree_in_number() {
    let provider = provider();
    let [first, _] = <[Image; 2]>::try_from(images()).unwrap();
    let one = request(vec![first], 0.0);
    let error = message(run(&provider, &one).unwrap_err());
    assert!(error.contains("2 image placeholders for 1 images"), "{error}");
    let none = request(vec![], 0.0);
    let error = message(run(&provider, &none).unwrap_err());
    assert!(error.contains("placeholders for 0 images"), "{error}");
    let mut three = request(images(), 0.0);
    three.prompt.push_str(" t36");
    let error = message(run(&provider, &three).unwrap_err());
    assert!(error.contains("3 image placeholders for 2 images"), "{error}");
}

#[test]
fn a_body_without_image_support_refuses_images() {
    use esp::infer::decoder::DecoderDevice;
    use esp_test_support::decoder as fixture;
    let provider = DecoderProvider::from_bytes(
        fixture::CONFIG_JSON.as_bytes(),
        fixture::tokenizer_json().as_bytes(),
        &fixture::weights_bytes(),
        "fixture",
        "burn-ndarray",
        &DecoderDevice::flex(),
    )
    .unwrap();
    let request = GenerationRequest { prompt: "t1 t5".into(), max_tokens: 4, images: images(), ..Default::default() };
    for result in [
        provider.generate_checkpointed(&request, None, &mut |_| Ok(()), &mut || false).map(drop),
        provider.generate(&request).map(drop),
    ] {
        assert!(matches!(&result, Err(InferError::Unsupported { feature, .. }) if feature == "images"), "{result:?}");
    }
}

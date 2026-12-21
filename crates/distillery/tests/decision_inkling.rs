#![cfg(all(feature = "decision", feature = "inference-inkling"))]

use distillery::decision::{chat_prompt_from_template, inkling_gpu_decider, streamed_blob_id};
use esp::infer::Acceptance;
use esp::infer::inkling::{InklingSettings, chat_template};
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;

#[test]
#[ignore = "needs the Inkling weights file (ESP_INKLING_DIR); reads all 19.5 GB"]
fn the_weights_file_hashes_in_a_stream() {
    let dir = PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR"));
    let path = dir.join("model-00001-of-00001.safetensors");
    let started = Instant::now();
    let id = streamed_blob_id(&path).unwrap();
    println!("{id} over {} bytes in {:.1?}", std::fs::metadata(&path).unwrap().len(), started.elapsed());
}

#[test]
#[ignore = "needs the Inkling 2 Mini checkpoint (ESP_INKLING_DIR) and the discrete GPU"]
fn inkling_makes_one_schema_bound_decision_that_replays() {
    let dir = PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR"));
    let gigabytes: usize = std::env::var("ESP_INKLING_EXPERT_CACHE_GB")
        .map_or(3, |value| value.parse().expect("a whole number"));
    let settings = InklingSettings::gpu(gigabytes << 30, 0);
    let operations = json!({
        "type": "object", "additionalProperties": false, "required": ["op"],
        "properties": {"op": {"enum": ["keep", "drop"]}}});
    let render = chat_prompt_from_template(
        chat_template(&dir).unwrap(),
        "Reply with one JSON object.".into(),
        "Should the note be kept? Answer {\"op\":\"keep\"} or {\"op\":\"drop\"}.".into(),
        json!({}),
    );
    let context = "Note: the meeting moved to Tuesday.";
    let prompt = render.render(context).unwrap();
    println!("prompt {prompt:?}");

    let loaded = Instant::now();
    let decider = inkling_gpu_decider(&dir, &settings, Acceptance::Exact, "Inkling-2-Mini", render).unwrap();
    println!("hashed and loaded in {:.1?}", loaded.elapsed());

    let asked = Instant::now();
    let decision = decider.decide(context, &operations, 12).unwrap();
    println!(
        "decision {} from {} in {:.1?}, {} tokens, {} prompt tokens",
        decision.checkpoint.text,
        decision.provider,
        asked.elapsed(),
        decision.tokens,
        decision.checkpoint.prompt_ids.len()
    );
    assert!(["keep", "drop"].contains(&decision.value["op"].as_str().unwrap()));
    assert_eq!(decision.tokens, decision.checkpoint.token_ids.len() as u64);
    assert!(decision.provider.starts_with("Inkling-2-Mini"));
    assert!(decision.checkpoint.session.is_some());

    let replayed = Instant::now();
    assert_eq!(decider.replay(&operations, &decision.checkpoint).unwrap(), decision);
    println!("replayed in {:.1?}", replayed.elapsed());

    let mut cut = decision.checkpoint.clone();
    cut.token_ids.pop();
    assert!(decider.replay(&operations, &cut).is_err());
    let narrower = json!({"type": "object", "additionalProperties": false, "required": ["op"],
                          "properties": {"op": {"const": "stop"}}});
    assert!(decider.replay(&narrower, &decision.checkpoint).is_err());
}

fn picture() -> esp::infer::Image {
    let (width, height) = (320usize, 240usize);
    let mut bytes = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let ramp = ((x + y) * 255 / (width + height)) as u8;
            bytes.extend(if x < width / 2 { [220, ramp, 20] } else { [20, ramp, 220] });
        }
    }
    esp::infer::Image::new(width, height, esp::infer::PixelFormat::Rgb, bytes).unwrap()
}

#[test]
#[ignore = "needs the Inkling 2 Mini checkpoint (ESP_INKLING_DIR) and the discrete GPU"]
fn inkling_decides_about_an_image_and_replays_only_with_that_image() {
    let dir = PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR"));
    let gigabytes: usize = std::env::var("ESP_INKLING_EXPERT_CACHE_GB")
        .map_or(3, |value| value.parse().expect("a whole number"));
    let settings = InklingSettings::gpu(gigabytes << 30, 0);
    let operations = json!({
        "type": "object", "additionalProperties": false, "required": ["op"],
        "properties": {"op": {"enum": ["red", "blue"]}}});
    let render = chat_prompt_from_template(
        chat_template(&dir).unwrap(),
        "Reply with one JSON object.".into(),
        "Which colour is the left half of the picture? Answer {\"op\":\"red\"} or {\"op\":\"blue\"}.".into(),
        json!({}),
    );
    let image = picture();
    let prompt = render.render_with_images("", 1).unwrap();
    println!("prompt {prompt:?}");

    let loaded = Instant::now();
    let decider = inkling_gpu_decider(&dir, &settings, Acceptance::Exact, "Inkling-2-Mini", render).unwrap();
    println!("hashed and loaded in {:.1?}", loaded.elapsed());

    let asked = Instant::now();
    let decision = decider
        .decide_until_with_images("", std::slice::from_ref(&image), &operations, 12, &|| false)
        .unwrap();
    println!(
        "decision {} from {} in {:.1?}, {} tokens, {} prompt tokens",
        decision.checkpoint.text,
        decision.provider,
        asked.elapsed(),
        decision.tokens,
        decision.checkpoint.prompt_ids.len()
    );
    assert!(["red", "blue"].contains(&decision.value["op"].as_str().unwrap()));
    let placeholder = decision.checkpoint.prompt_ids.iter().filter(|id| **id == 200_054).count();
    assert_eq!(placeholder, 48);
    let record = serde_json::to_string(&decision.checkpoint).unwrap();
    assert!(record.len() < 16 << 10, "{} bytes", record.len());
    assert!(!decision.checkpoint.request.images[0].has_pixels());
    assert_eq!(decision.checkpoint.request.images[0], image);

    let replayed = Instant::now();
    assert_eq!(
        decider.replay_with_images(&operations, &decision.checkpoint, std::slice::from_ref(&image)).unwrap(),
        decision
    );
    println!("replayed in {:.1?}", replayed.elapsed());

    let mut bytes = image.bytes().to_vec();
    bytes[0] ^= 1;
    let other = esp::infer::Image::new(image.width(), image.height(), image.format(), bytes).unwrap();
    let refused = Instant::now();
    assert!(decider.replay_with_images(&operations, &decision.checkpoint, &[other]).is_err());
    assert!(decider.replay(&operations, &decision.checkpoint).is_err());
    let bare = [image.record()];
    assert!(decider.replay_with_images(&operations, &decision.checkpoint, &bare).is_err());
    println!("three refusals in {:.1?}", refused.elapsed());
}

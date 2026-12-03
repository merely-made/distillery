// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Inkling's own chat template, rendered here, tokenizes to the ids the
//! reference's `apply_chat_template` made (the fourth case of
//! `inkling2_mini_scores.json`; `reference_inkling_scores.py`'s CHAT).
//!
//! `ESP_INKLING_DIR=/path/to/Inkling-2-Mini cargo test -p esp --features inkling,decoder-flex,chat-template --test inkling_chat -- --ignored --nocapture`

use std::path::PathBuf;

use esp::infer::chat::{ChatMessage, ChatTemplate, Part};
use esp::infer::inkling::{Image, InklingConfig, PixelFormat, chat_template};
use serde::Deserialize;
use tokenizers::Tokenizer;

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
}

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

fn directory() -> PathBuf {
    PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR must be set"))
}

#[test]
#[ignore = "needs ESP_INKLING_DIR (the tokenizer and the template; no weights are read)"]
fn the_checkpoints_template_renders_the_references_chat_ids() {
    check(&directory(), &chat_template(&directory()).unwrap());
}

fn check(directory: &std::path::Path, template: &ChatTemplate) {
    let reference: Reference = serde_json::from_slice(include_bytes!("inkling2_mini_scores.json")).unwrap();
    let case = &reference.cases[3];
    let messages = [ChatMessage::new("user", "Name the largest planet in the solar system.")];
    let rendered = template.render(&messages, &serde_json::Value::Null).unwrap();
    println!("{rendered:?}");
    let tokenizer = Tokenizer::from_file(directory.join("tokenizer.json")).unwrap();
    let ids = tokenizer.encode(rendered.as_str(), false).unwrap().get_ids().to_vec();
    assert_eq!(ids, case.ids);
    assert_eq!(rendered, case.text);
}

#[derive(Deserialize)]
struct SizedImage {
    width: usize,
    height: usize,
    format: String,
}

#[derive(Deserialize)]
struct ImageCase {
    name: String,
    text: String,
    ids: Vec<u32>,
    images: Vec<SizedImage>,
}

#[derive(Deserialize)]
struct ImageReference {
    image_token_id: u32,
    cases: Vec<ImageCase>,
}

/// A user message of its images then its text renders with one placeholder
/// per image; with each placeholder repeated to its image's token count, as
/// the provider does, the text and the tokenized ids are the reference's (the
/// published cases of `inkling2_mini_image_scores.json`).
#[test]
#[ignore = "needs ESP_INKLING_DIR (the tokenizer, config and template; no weights are read)"]
fn an_image_message_renders_to_the_references_expanded_ids() {
    let directory = directory();
    let template = chat_template(&directory).unwrap();
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    let block = config.vision_config.block_size();
    let tokenizer = Tokenizer::from_file(directory.join("tokenizer.json")).unwrap();
    let reference: ImageReference = serde_json::from_slice(include_bytes!("inkling2_mini_image_scores.json")).unwrap();
    assert_eq!(reference.image_token_id, config.image_token_id);
    let placeholder = tokenizer.decode(&[config.image_token_id], false).unwrap();
    for case in &reference.cases {
        let tokens: Vec<usize> = case
            .images
            .iter()
            .map(|image| {
                let format = if image.format == "rgb" { PixelFormat::Rgb } else { PixelFormat::Rgba };
                let bytes = vec![0; image.width * image.height * format.channels()];
                Image::new(image.width, image.height, format, bytes).unwrap().tokens(block)
            })
            .collect();
        let mut parts = vec![Part::Image {}; tokens.len()];
        parts.push(Part::Text { text: text_of(&case.text) });
        let rendered = template.render(&[ChatMessage::with_parts("user", parts)], &serde_json::Value::Null).unwrap();
        assert_eq!(rendered.matches(&placeholder).count(), tokens.len(), "{}: one placeholder per image", case.name);

        // Text: each placeholder repeated to its image's tokens.
        let mut pieces = rendered.split(&placeholder);
        let mut text = pieces.next().unwrap().to_string();
        for (count, piece) in tokens.iter().zip(pieces) {
            text.push_str(&placeholder.repeat(*count));
            text.push_str(piece);
        }
        assert_eq!(text, case.text, "{}", case.name);

        // Ids: tokenize the one-placeholder text, then expand as D30 says.
        let ids = tokenizer.encode(rendered.as_str(), false).unwrap().get_ids().to_vec();
        let mut counts = tokens.iter();
        let mut expanded = Vec::new();
        for id in ids {
            match (id == config.image_token_id).then(|| counts.next()).flatten() {
                Some(count) => expanded.extend(std::iter::repeat_n(id, *count)),
                None => expanded.push(id),
            }
        }
        assert_eq!(expanded, case.ids, "{}", case.name);
    }
}

/// The user's own words in a case: what follows the last `<|content_text|>`.
fn text_of(rendered: &str) -> String {
    let (_, tail) = rendered.rsplit_once("<|content_text|>").unwrap();
    tail.trim_end_matches("<|end_message|>").to_string()
}

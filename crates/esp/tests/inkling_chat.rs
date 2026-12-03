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

use esp::infer::chat::{ChatMessage, ChatTemplate};
use esp::infer::inkling::chat_template;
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

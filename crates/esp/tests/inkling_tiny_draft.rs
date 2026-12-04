// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The prediction head beside a separate PyTorch transcription of vLLM's
//! drafter on the small model (inkling-body P5, D38). The fixture holds, per
//! prompt token, the four main-model states the head reads, and for drafts
//! after 1, 5, 20 and 39 tokens the block's hidden rows, base and final
//! logits, Markov states and greedy tokens.

use std::path::PathBuf;

use burn::tensor::{Device, Int, Tensor, TensorData};
use esp::infer::decoder::Body;
use esp::infer::inkling::{Checkpoint, Draft, DraftPlacement, InklingConfig, InklingModel, InklingSettings, InklingState};

/// As `inkling_tiny.rs`.
const TOLERANCE: f32 = 1e-4;

fn directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling_tiny")
}

fn model(draft: DraftPlacement) -> InklingModel {
    let directory = directory();
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    let checkpoint = Checkpoint::open(&directory, &config).unwrap();
    let settings = InklingSettings { draft, ..InklingSettings::default() };
    InklingModel::load(checkpoint, &settings, &Device::flex()).unwrap()
}

#[derive(serde::Deserialize)]
struct Case {
    read: usize,
    anchor: u32,
    hidden: Vec<Vec<f32>>,
    base_logits: Vec<Vec<f32>>,
    logits: Vec<Vec<f32>>,
    states: Vec<Vec<f32>>,
    drafts: Vec<u32>,
    choice_margin: f32,
}

#[derive(serde::Deserialize)]
struct Reference {
    prompt: Vec<i64>,
    vocab: usize,
    features: Vec<Vec<Vec<f32>>>,
    cases: Vec<Case>,
}

fn reference() -> Reference {
    let path = directory().join("reference_draft.json");
    let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_slice(&bytes).unwrap()
}

fn rows<const D: usize>(t: Tensor<D>) -> Vec<Vec<f32>> {
    let width = t.dims()[D - 1];
    t.into_data().try_to_vec::<f32>().unwrap().chunks(width).map(<[f32]>::to_vec).collect()
}

fn apart(ours: &[Vec<f32>], theirs: &[Vec<f32>]) -> f32 {
    assert_eq!(ours.len(), theirs.len());
    ours.iter()
        .zip(theirs)
        .flat_map(|(a, b)| {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).map(|(a, b)| (a - b).abs())
        })
        .fold(0.0, f32::max)
}

/// Read `tokens` in `pieces`, returning the head's features of every token.
fn read(model: &InklingModel, state: &mut InklingState, tokens: &[i64], pieces: &[usize]) -> Vec<Vec<f32>> {
    let (mut at, mut features) = (0, Vec::new());
    for &piece in pieces {
        let ids = Tensor::<1, Int>::from_data(TensorData::new(tokens[at..at + piece].to_vec(), [piece]), &Device::flex());
        let (_, captured) = model.read_row_features(model.embed_row(ids), state).unwrap();
        features.extend(rows(captured.expect("drafting is on")));
        at += piece;
    }
    assert_eq!(at, tokens.len());
    features
}

#[test]
fn drafts_match_the_reference() {
    let (reference, model) = (reference(), model(DraftPlacement::Body));
    assert_eq!(model.vocab_size(), reference.vocab);
    let flat: Vec<Vec<f32>> = reference.features.iter().flatten().cloned().collect();
    let mut state = model.new_state();
    let features = apart(&read(&model, &mut state, &reference.prompt, &[reference.prompt.len()]), &flat);
    println!("features: {features:e}");

    let (mut hidden, mut base, mut logits, mut states) = (0f32, 0f32, 0f32, 0f32);
    let mut tokens = Vec::new();
    for case in &reference.cases {
        assert_eq!(i64::from(case.anchor), reference.prompt[case.read]);
        let mut state = model.new_state();
        read(&model, &mut state, &reference.prompt[..case.read], &[case.read]);
        let draft: Draft = model.draft(&state, case.anchor).unwrap();
        let measured = [
            apart(&rows(draft.hidden), &case.hidden),
            apart(&rows(draft.base_logits), &case.base_logits),
            apart(&rows(draft.logits), &case.logits),
            apart(&rows(draft.states), &case.states),
        ];
        println!(
            "read {}: hidden {:e}, base logits {:e}, logits {:e}, states {:e}, margin {:e}, drafts {:?} / {:?}",
            case.read, measured[0], measured[1], measured[2], measured[3], case.choice_margin, draft.tokens, case.drafts
        );
        hidden = hidden.max(measured[0]);
        base = base.max(measured[1]);
        logits = logits.max(measured[2]);
        states = states.max(measured[3]);
        tokens.push((draft.tokens, case.drafts.clone()));
    }
    println!("largest: features {features:e}, hidden {hidden:e}, base logits {base:e}, states {states:e}, logits {logits:e}");
    for (quantity, value) in [("features", features), ("hidden", hidden), ("base logits", base), ("states", states), ("logits", logits)] {
        assert!(value < TOLERANCE, "{quantity} differ by {value}");
    }
    for (ours, theirs) in tokens {
        assert_eq!(ours, theirs);
    }
}

/// The context kept across uneven reads (past the local layers' window) gives
/// the draft one whole read gives.
#[test]
fn a_prompt_read_in_pieces_drafts_as_one_read_whole() {
    let (reference, model) = (reference(), model(DraftPlacement::Body));
    let prompt = &reference.prompt[..39];
    let mut whole = model.new_state();
    read(&model, &mut whole, prompt, &[39]);
    let mut pieces = model.new_state();
    read(&model, &mut pieces, prompt, &[1, 2, 5, 17, 14]);
    let anchor = reference.prompt[39] as u32;
    let (a, b) = (model.draft(&whole, anchor).unwrap(), model.draft(&pieces, anchor).unwrap());
    let difference = apart(&rows(a.logits), &rows(b.logits));
    println!("pieces against whole: {difference:e}");
    assert!(difference < TOLERANCE, "{difference}");
    assert_eq!(a.tokens, b.tokens);
}

#[test]
fn off_captures_nothing_and_refuses_a_draft() {
    let model = model(DraftPlacement::Off);
    let mut state = model.new_state();
    let ids = Tensor::<1, Int>::from_data(TensorData::new(vec![1i64, 2, 3], [3]), &Device::flex());
    let (_, features) = model.read_row_features(model.embed_row(ids), &mut state).unwrap();
    assert!(features.is_none());
    assert!(model.draft(&state, 4).is_err());
}

#[test]
fn a_draft_needs_a_read_token_and_a_known_anchor() {
    let model = model(DraftPlacement::Body);
    let mut state = model.new_state();
    assert!(model.draft(&state, 1).is_err());
    let ids = Tensor::<1, Int>::from_data(TensorData::new(vec![1i64, 2], [2]), &Device::flex());
    model.read_row(model.embed_row(ids), &mut state).unwrap();
    assert!(model.draft(&state, model.vocab_size() as u32).is_err());
    let drafted = model.config().mtp_config.as_ref().unwrap().drafted();
    assert_eq!(model.draft(&state, 3).unwrap().tokens.len(), drafted);
    // A rewind to the start empties the head's context with it.
    model.rewind(&mut state, 0);
    assert!(model.draft(&state, 1).is_err());
}

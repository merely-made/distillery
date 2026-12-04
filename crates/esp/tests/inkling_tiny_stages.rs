// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The small Inkling model split into two or three stages (inkling-body P6,
//! D52 to D55), in this process on the CPU, every hop crossing the v2 wire:
//! every row's scores, the provider's tokens greedy and seeded, rewinds within
//! the depth and drafts with the head on agree with the whole body.

use std::cell::Cell;
use std::path::PathBuf;

use burn::tensor::{Device, Int, Tensor, TensorData};
use esp::infer::decoder::stage::{LayerRange, ServedStage, WireCall};
use esp::infer::decoder::{Body, DecoderProvider};
use esp::infer::inkling::stage::{InklingStage, LocalStages, StagePass, decode_pass, encode_pass};
use esp::infer::inkling::{Checkpoint, DraftPlacement, InklingConfig, InklingModel, InklingSettings, InklingState};
use esp::infer::provider::GenerationCheckpoint;
use esp::infer::{GenerationRequest, InferError, InferenceProvider};
use tokenizers::Tokenizer;

const TOLERANCE: f32 = 1e-5;
const BLOCK: usize = 8;
/// Bytes one frame may take.
const LIMIT: usize = 1 << 20;
/// Every way D52 allows the small model to be cut.
const SPLITS: [&[usize]; 3] = [&[0, 6, 24], &[0, 18, 24], &[0, 6, 18, 24]];

fn directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling_tiny")
}

fn checkpoint() -> Checkpoint {
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory().join("config.json")).unwrap()).unwrap();
    Checkpoint::open(&directory(), &config).unwrap()
}

fn settings(draft: DraftPlacement) -> InklingSettings {
    InklingSettings { expert_cache_bytes: 64 << 20, draft, ..InklingSettings::default() }
}

fn whole(draft: DraftPlacement) -> InklingModel {
    InklingModel::load(checkpoint(), &settings(draft), &Device::flex()).unwrap()
}

fn stages(cuts: &[usize]) -> Vec<InklingStage> {
    cuts.windows(2)
        .map(|w| {
            let range = LayerRange { first: w[0], end: w[1] };
            InklingStage::load(checkpoint(), &settings(DraftPlacement::Off), range, &Device::flex()).unwrap()
        })
        .collect()
}

fn staged(draft: DraftPlacement, cuts: &[usize]) -> InklingModel {
    let chain = LocalStages::new(stages(cuts), LIMIT).unwrap();
    let model = InklingModel::load_staged(checkpoint(), &settings(draft), &Device::flex(), Box::new(chain)).unwrap();
    assert!(model.is_staged());
    model
}

/// The reference prompt then its greedy continuation, 52 tokens.
fn tokens() -> Vec<i64> {
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(directory().join("reference.json")).unwrap()).unwrap();
    let ids = |key: &str| -> Vec<i64> { serde_json::from_value(json[key].clone()).unwrap() };
    let mut all = ids("prompt");
    all.extend(ids("continuation"));
    all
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

fn read(model: &InklingModel, state: &mut InklingState, tokens: &[i64]) -> Vec<Vec<f32>> {
    let ids = Tensor::<1, Int>::from_data(TensorData::new(tokens.to_vec(), [tokens.len()]), &Device::flex());
    rows(model.scores(model.read_row(model.embed_row(ids), state).unwrap()))
}

fn read_singly(model: &InklingModel, state: &mut InklingState, tokens: &[i64]) -> Vec<Vec<f32>> {
    tokens.iter().flat_map(|&token| read(model, state, &[token])).collect()
}

fn ids(tokens: &[i64]) -> Tensor<2, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [1, tokens.len()]), &Device::flex())
}

#[test]
fn every_row_agrees_with_the_whole_body_for_each_split() {
    let all = tokens();
    let reference = whole(DraftPlacement::Cpu);
    for cuts in SPLITS {
        let model = staged(DraftPlacement::Cpu, cuts);
        let (mut a, mut b) = (reference.new_state(), model.new_state());
        // A prompt read in one pass (all rows), then rows, then single tokens.
        let mut worst = 0f32;
        for part in [&all[..40], &all[40..44]] {
            let theirs = rows(reference.read_rows(ids(part), &mut a).unwrap());
            let ours = rows(model.read_rows(ids(part), &mut b).unwrap());
            assert_eq!(ours.len(), part.len(), "a row per position");
            worst = worst.max(apart(&ours, &theirs));
        }
        worst = worst.max(apart(&read_singly(&model, &mut b, &all[44..]), &read_singly(&reference, &mut a, &all[44..])));
        // The head's states came back: the drafts agree.
        let anchor = 5;
        let (ours, theirs) = (model.draft(&b, anchor).unwrap(), reference.draft(&a, anchor).unwrap());
        assert_eq!(ours.tokens, theirs.tokens, "{cuts:?}");
        worst = worst.max(apart(&rows(ours.logits), &rows(theirs.logits)));
        println!("split {cuts:?}: rows and drafts within {worst:e}");
        assert!(worst <= TOLERANCE, "{cuts:?}: {worst}");
    }
}

/// As `inkling_tiny_rewind.rs`, without cloning a staged state (its rows are
/// in the stages): read `n`, a block of 8, rewind to `n + k`, draft, read on
/// singly; beside the whole body doing the same and one that never read the
/// dropped tokens.
#[test]
fn a_rewind_within_the_depth_reads_on_and_drafts_as_if_never_read() {
    let all = tokens();
    let reference = whole(DraftPlacement::Cpu);
    let model = staged(DraftPlacement::Cpu, SPLITS[2]);
    assert!(model.rewind_depth() >= BLOCK);
    let (mut against_whole, mut against_never, mut drafts) = (0f32, 0f32, 0usize);
    let run = |body: &InklingModel, n: usize, k: usize| {
        let mut state = body.new_state();
        read(body, &mut state, &all[..n]);
        read(body, &mut state, &all[n..n + BLOCK]);
        assert_eq!(body.rewind(&mut state, n + k), n + k);
        let draft = body.draft(&state, all[n + k] as u32).unwrap();
        let next = &all[n + k..(n + k + 4).min(all.len())];
        (draft.tokens, rows(draft.logits), read_singly(body, &mut state, next))
    };
    for n in [1, 5, 12, 17, 33, 40] {
        for k in 1..=BLOCK {
            let (tokens, logits, scores) = run(&model, n, k);
            let (whole_tokens, whole_logits, whole_scores) = run(&reference, n, k);
            assert_eq!(tokens, whole_tokens, "n {n}, k {k}");
            against_whole = against_whole.max(apart(&scores, &whole_scores)).max(apart(&logits, &whole_logits));
            let mut never = reference.new_state();
            read(&reference, &mut never, &all[..n]);
            read(&reference, &mut never, &all[n..n + k]);
            let next = &all[n + k..(n + k + 4).min(all.len())];
            against_never = against_never.max(apart(&scores, &read_singly(&reference, &mut never, next)));
            drafts += 1;
        }
    }
    println!("staged rewinds: against the whole body {against_whole:e}, against never reading {against_never:e}, {drafts} drafts equal");
    assert!(against_whole <= TOLERANCE, "{against_whole}");
    assert!(against_never <= TOLERANCE, "{against_never}");
}

#[test]
fn a_rewind_past_the_depth_or_to_zero_starts_over() {
    let all = tokens();
    let model = staged(DraftPlacement::Cpu, SPLITS[0]);
    let reach = model.rewind_depth();
    let mut state = model.new_state();
    read(&model, &mut state, &all[..40]);
    read(&model, &mut state, &all[40..48]);
    assert_eq!(model.rewind(&mut state, 60), 48);
    assert_eq!(model.rewind(&mut state, 48 - reach - 1), 0);
    let ours = read(&model, &mut state, &all[..20]);
    let mut fresh = whole(DraftPlacement::Cpu).new_state();
    let theirs = read(&whole(DraftPlacement::Cpu), &mut fresh, &all[..20]);
    assert!(apart(&ours, &theirs) <= TOLERANCE);
    assert_eq!(model.rewind(&mut state, 0), 0);
    assert!(model.draft(&state, 1).is_err(), "nothing is read");
}

fn words(ids: &[u32]) -> String {
    ids.iter().map(|id| format!("t{id}")).collect::<Vec<_>>().join(" ")
}

/// Words `t0` to `t36`, one per id the model scores.
fn tokenizer() -> Tokenizer {
    let vocab: Vec<String> = (0..37).map(|i| format!("\"t{i}\": {i}")).collect();
    let json = format!(
        r#"{{"version": "1.0", "pre_tokenizer": {{"type": "Whitespace"}},
            "model": {{"type": "WordLevel", "vocab": {{{}}}, "unk_token": "t0"}}}}"#,
        vocab.join(", ")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn provider(model: InklingModel) -> DecoderProvider<InklingModel> {
    DecoderProvider::from_parts(model, tokenizer(), "inkling-tiny", "burn-flex")
}

fn request(max_tokens: usize, temperature: f32) -> GenerationRequest {
    let prompt: Vec<u32> = tokens()[..40].iter().map(|&id| id as u32).collect();
    GenerationRequest {
        prompt: words(&prompt),
        max_tokens,
        temperature,
        top_p: (temperature > 0.0).then_some(0.95),
        seed: (temperature > 0.0).then_some(7),
        ..Default::default()
    }
}

fn pause(provider: &DecoderProvider<InklingModel>, request: &GenerationRequest, at: usize) -> GenerationCheckpoint {
    let n = Cell::new(0);
    let mut commit = |cp: &GenerationCheckpoint| -> Result<(), InferError> {
        n.set(cp.token_ids.len());
        Ok(())
    };
    provider.generate_checkpointed(request, None, &mut commit, &mut || n.get() >= at).unwrap()
}

/// The staged provider, with the head on, commits what the whole body with
/// it off commits, whole and resumed from every pause boundary.
#[test]
fn the_provider_commits_the_same_tokens_greedy_and_seeded() {
    let off = provider(whole(DraftPlacement::Off));
    let model = staged(DraftPlacement::Cpu, SPLITS[2]);
    let counters = model.counters();
    let ours = provider(model);
    for (max_tokens, temperature) in [(12, 0.0), (12, 0.85), (30, 0.0)] {
        let request = request(max_tokens, temperature);
        let theirs = off.generate_checkpointed(&request, None, &mut |_| Ok(()), &mut || false).unwrap();
        let run = ours.generate_checkpointed(&request, None, &mut |_| Ok(()), &mut || false).unwrap();
        assert_eq!(run.token_ids, theirs.token_ids, "temperature {temperature}");
        assert_eq!(run.draws, theirs.draws);
        if max_tokens == 12 {
            for at in 0..theirs.token_ids.len() {
                let paused = pause(&ours, &request, at);
                let resumed = ours.generate_checkpointed(&request, Some(&paused), &mut |_| Ok(()), &mut || false).unwrap();
                assert_eq!(resumed.token_ids, theirs.token_ids, "boundary {at}, temperature {temperature}");
            }
        }
        println!("staged provider, {max_tokens} asked, temperature {temperature}: {} tokens equal", run.token_ids.len());
    }
    assert!(counters.counts().drafts > 0, "the head drafted through the stages");
}

#[test]
fn cuts_inside_a_block_or_the_loop_are_refused() {
    for (first, end) in [(0, 5), (6, 12), (12, 18), (0, 23), (18, 18)] {
        let refused = InklingStage::load(checkpoint(), &settings(DraftPlacement::Off), LayerRange { first, end }, &Device::flex());
        assert!(refused.is_err(), "{first}..{end}");
    }
    assert!(LocalStages::new(stages(&[0, 6]), LIMIT).is_err(), "short of the last layer");
    let mut gap = stages(&[0, 6]);
    gap.extend(stages(&[18, 24]));
    assert!(LocalStages::new(gap, LIMIT).is_err(), "a gap");
}

/// A stage holds one run: a read from another run, or at another position,
/// is refused until a read at 0; a frame over its limit is refused.
#[test]
fn a_stage_refuses_another_runs_reads_and_oversized_frames() {
    let stage = stages(&[0, 6]).remove(0);
    let device = Device::flex();
    let pass = |tokens: usize| StagePass {
        hidden: Tensor::<2>::ones([tokens, 32], &device),
        saved: Vec::new(),
        captured: Vec::new(),
        finished: false,
    };
    let call = |run: u64, start: usize| WireCall { run, start, capture: false };
    assert!(stage.forward(call(1, 0), pass(3)).is_ok());
    assert!(stage.forward(call(1, 3), pass(1)).is_ok());
    assert!(stage.forward(call(2, 4), pass(1)).is_err(), "another run");
    assert!(stage.forward(call(1, 5), pass(1)).is_err(), "another position");
    assert!(stage.forward(call(1, 4), pass(2)).is_ok(), "rows after the first read");
    assert!(stage.rewind(call(1, 6), 4).is_ok());
    assert!(stage.rewind(call(1, 4), 4 + 1).is_err(), "forward is not a rewind");
    assert!(stage.forward(call(2, 0), pass(2)).is_ok(), "a read at 0 begins a run");
    assert!(stage.forward(call(1, 4), pass(1)).is_err(), "the old run is gone");

    let bytes = encode_pass(pass(2), LIMIT).unwrap();
    assert!(ServedStage::forward_wire(&stage, call(3, 0), &bytes, bytes.len() - 1).is_err());
    let answer = ServedStage::forward_wire(&stage, call(3, 0), &bytes, LIMIT).unwrap();
    let back = decode_pass(&answer, stage.config(), 2, LIMIT, &device).unwrap();
    assert!(!back.finished);
    assert_eq!(back.saved.len(), 1, "layer 0 opens a block");
    assert!(decode_pass(&answer, stage.config(), 1, LIMIT, &device).is_err(), "more rows than allowed");
}

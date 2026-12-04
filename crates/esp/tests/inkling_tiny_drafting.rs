// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The Inkling body joined to the shared drafting step (inkling-body P5, D40
//! to D42, D51) on the small model in `fixtures/inkling_tiny`, on the CPU.
//! Under exact match a run with the head placed on the CPU commits what a run
//! with it off commits, through the provider and the plain loop. The small
//! random head is rarely right, so a wrapper that drafts the known
//! continuation proves the accepting path on the real rewind and row read.

use std::cell::Cell;
use std::path::PathBuf;
use std::sync::Arc;

use burn::tensor::{Device, Int, Tensor, TensorData};
use esp::infer::decoder::{Body, DecoderProvider, ImageSlot, Sampler, TokenPicker, generate_ids_with};
use esp::infer::inkling::{
    Checkpoint, Counters, Counts, DraftPlacement, Image, InklingConfig, InklingModel, InklingSettings, InklingState,
    PixelFormat,
};
use esp::infer::provider::GenerationCheckpoint;
use esp::infer::{GenerationRequest, InferError, InferenceProvider};
use tokenizers::Tokenizer;

/// Rows read together against one at a time: a batch-size difference, as in
/// `inkling_tiny_rewind.rs`.
const ROWS_TOLERANCE: f32 = 1e-5;

fn directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling_tiny")
}

fn json(name: &str) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(directory().join(name)).unwrap()).unwrap()
}

/// The reference prompt (40 ids) and its 12-token greedy continuation.
fn reference() -> (Vec<u32>, Vec<u32>) {
    let reference = json("reference.json");
    let ids = |key: &str| -> Vec<u32> { serde_json::from_value(reference[key].clone()).unwrap() };
    (ids("prompt"), ids("continuation"))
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

/// The small model with the head at `draft`; with the image fixture's
/// placeholder id when `image` is set.
fn model(draft: DraftPlacement, image: bool) -> InklingModel {
    let mut config = json("config.json");
    if image {
        config["image_token_id"] = json("reference_image.json")["image_token_id"].clone();
    }
    let config = InklingConfig::from_json_bytes(&serde_json::to_vec(&config).unwrap()).unwrap();
    let checkpoint = Checkpoint::open(&directory(), &config).unwrap();
    let settings = InklingSettings { expert_cache_bytes: 64 << 20, draft, ..InklingSettings::default() };
    InklingModel::load(checkpoint, &settings, &Device::flex()).unwrap()
}

fn provider<M: Body>(model: M) -> DecoderProvider<M> {
    DecoderProvider::from_parts(model, tokenizer(), "inkling-tiny", "burn-flex")
}

fn images() -> Vec<Image> {
    json("reference_image.json")["images"]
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

/// As `inkling_image_provider.rs`: each image's run of placeholders as one.
const IMAGE_PROMPT: &str = "t13 t23 t0 t32 t7 t1 t11 t5 t36 t35 t0 t20 t21 t28 t36 t35 t13 t0 t30 t33 t2 t16";

fn request(prompt: String, max_tokens: usize, temperature: f32, images: Vec<Image>) -> GenerationRequest {
    GenerationRequest {
        prompt,
        max_tokens,
        temperature,
        top_p: (temperature > 0.0).then_some(0.95),
        // 42 samples the end token first on the reference prompt.
        seed: (temperature > 0.0).then_some(7),
        images,
        ..Default::default()
    }
}

/// A run of `request` paused once `at` tokens are committed.
fn pause<M: Body>(provider: &DecoderProvider<M>, request: &GenerationRequest, at: usize) -> GenerationCheckpoint {
    let n = Cell::new(0);
    let mut commit = |cp: &GenerationCheckpoint| -> Result<(), InferError> {
        n.set(cp.token_ids.len());
        Ok(())
    };
    provider.generate_checkpointed(request, None, &mut commit, &mut || n.get() >= at).unwrap()
}

/// `drafted` pauses at every boundary and resumes to `off`'s whole run, and
/// its whole run equals `off`'s. A pause made by `off` resumes under
/// `drafted` too (D44: off and exact replay each other).
fn every_boundary<A: Body, B: Body>(off: &DecoderProvider<A>, drafted: &DecoderProvider<B>, request: &GenerationRequest) -> usize {
    let whole = off.generate_checkpointed(request, None, &mut |_| Ok(()), &mut || false).unwrap();
    let ours = drafted.generate_checkpointed(request, None, &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!(ours.token_ids, whole.token_ids, "whole run, temperature {}", request.temperature);
    assert_eq!(ours.text, whole.text);
    assert_eq!(ours.draws, whole.draws);
    let tokens = whole.token_ids.len();
    assert!(tokens > 1, "the check needs tokens to pause between");
    for at in 0..tokens {
        for paused in [pause(drafted, request, at), pause(off, request, at)] {
            assert_eq!(paused.token_ids.len(), at);
            assert_eq!(paused.draws, if request.temperature > 0.0 { at as u64 } else { 0 });
            let resumed = drafted.generate_checkpointed(request, Some(&paused), &mut |_| Ok(()), &mut || false).unwrap();
            assert_eq!(resumed.token_ids, whole.token_ids, "boundary {at}, temperature {}", request.temperature);
            assert_eq!(resumed.text, whole.text);
            assert!(resumed.complete);
        }
    }
    tokens
}

fn counted(placement: DraftPlacement, image: bool) -> (InklingModel, Arc<Counters>) {
    let model = model(placement, image);
    let counters = model.counters();
    (model, counters)
}

fn report(label: &str, tokens: usize, counts: Counts) {
    println!(
        "{label}: {tokens} tokens, {} reads, {} rows read, {} drafts, {} drafted",
        counts.reads, counts.rows, counts.drafts, counts.drafted
    );
}

#[test]
fn the_provider_commits_the_same_tokens_at_every_pause_boundary_with_the_head_on_the_cpu() {
    let (prompt, continuation) = reference();
    let off = provider(model(DraftPlacement::Off, false));
    let (cpu, counters) = counted(DraftPlacement::Cpu, false);
    assert!(cpu.drafts());
    let cpu = provider(cpu);
    for (max_tokens, temperature) in [(12, 0.0), (12, 0.85), (30, 0.0), (30, 0.85)] {
        let request = request(words(&prompt), max_tokens, temperature, vec![]);
        let before = counters.counts();
        let tokens = every_boundary(&off, &cpu, &request);
        report(&format!("provider, {max_tokens} asked, temperature {temperature}, all boundaries"), tokens, counters.counts().since(&before));
        if temperature == 0.0 && max_tokens == 12 {
            let whole = off.generate_checkpointed(&request, None, &mut |_| Ok(()), &mut || false).unwrap();
            assert_eq!(whole.token_ids, continuation, "the reference's greedy continuation");
        }
    }
    assert!(counters.counts().drafts > 0, "the head drafted");
}

#[test]
fn an_image_prompt_commits_the_same_tokens_at_every_pause_boundary() {
    let off = provider(model(DraftPlacement::Off, true));
    let (cpu, counters) = counted(DraftPlacement::Cpu, true);
    let cpu = provider(cpu);
    for temperature in [0.0, 0.85] {
        let request = request(IMAGE_PROMPT.into(), 12, temperature, images());
        let tokens = every_boundary(&off, &cpu, &request);
        assert_eq!(tokens, 12);
    }
    report("image prompt, all boundaries", 12, counters.counts());
    assert!(counters.counts().drafts > 0);
}

#[test]
fn the_plain_loop_commits_the_same_tokens_greedy_and_seeded() {
    let (prompt, continuation) = reference();
    let (off, off_counters) = counted(DraftPlacement::Off, false);
    let (cpu, cpu_counters) = counted(DraftPlacement::Cpu, false);
    for (max_new, seed) in [(12, None), (40, None), (12, Some(7u64)), (40, Some(7))] {
        let picker = || match seed {
            None => TokenPicker::Greedy,
            Some(seed) => TokenPicker::Sampled(Sampler::new(0.85, Some(0.95), seed)),
        };
        let (a, b) = (off_counters.counts(), cpu_counters.counts());
        let undrafted = generate_ids_with(&off, &prompt, max_new, off.eos_token_ids(), &mut picker(), &mut |_| std::ops::ControlFlow::Continue(()));
        let drafted = generate_ids_with(&cpu, &prompt, max_new, cpu.eos_token_ids(), &mut picker(), &mut |_| std::ops::ControlFlow::Continue(()));
        assert_eq!(drafted, undrafted, "{max_new} tokens, seed {seed:?}");
        if seed.is_none() && max_new == 12 {
            assert_eq!(drafted, continuation);
        }
        report(&format!("plain loop off, {max_new}, seed {seed:?}"), undrafted.len(), off_counters.counts().since(&a));
        report(&format!("plain loop cpu, {max_new}, seed {seed:?}"), drafted.len(), cpu_counters.counts().since(&b));
    }
}

fn ids(tokens: &[u32]) -> Tensor<2, Int> {
    let data: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
    Tensor::from_data(TensorData::new(data, [1, tokens.len()]), &Device::flex())
}

fn values(t: Tensor<3>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

fn largest(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

/// One `read_rows` of a checked block against reading its ids one at a time,
/// and its last row against `read` of the same ids; at starts inside and past
/// both windows.
#[test]
fn rows_read_together_agree_with_rows_read_one_at_a_time() {
    let (prompt, continuation) = reference();
    let all: Vec<u32> = prompt.iter().chain(&continuation).copied().collect();
    let (model, counters) = counted(DraftPlacement::Cpu, false);
    let vocab = model.vocab_size();
    let (mut singly_worst, mut last_worst) = (0f32, 0f32);
    for start in [1, 9, 20, 40] {
        let mut base = model.new_state();
        model.read(ids(&all[..start]), &mut base).unwrap();
        let block = &all[start..start + 8];
        let (mut together, mut singly, mut whole) = (base.clone(), base.clone(), base.clone());
        let before = counters.counts();
        let rows = model.read_rows(ids(block), &mut together).unwrap();
        let used = counters.counts().since(&before);
        assert_eq!((used.reads, used.rows), (1, 8), "one pass of eight rows");
        assert_eq!(rows.dims(), [1, 8, vocab]);
        let rows = values(rows);
        let one_at_a_time: Vec<f32> = block.iter().flat_map(|&id| values(model.read(ids(&[id]), &mut singly).unwrap())).collect();
        let last = values(model.read(ids(block), &mut whole).unwrap());
        singly_worst = singly_worst.max(largest(&rows, &one_at_a_time));
        last_worst = last_worst.max(largest(&rows[7 * vocab..], &last));
        assert_eq!(model.position(&together), start + 8);
        // The head's context the row read keeps drafts as the single reads' does.
        let anchor = all[start + 8];
        let (a, b) = (Body::draft(&model, &together, anchor, &mut argmax).unwrap(), Body::draft(&model, &singly, anchor, &mut argmax).unwrap());
        assert_eq!(a, b, "start {start}");
    }
    println!("read_rows against single reads: {singly_worst:e}; last row against read: {last_worst:e}");
    assert!(singly_worst <= ROWS_TOLERANCE, "{singly_worst}");
    assert!(last_worst <= ROWS_TOLERANCE, "{last_worst}");
}

fn argmax(row: &[f32]) -> u32 {
    row.iter().enumerate().fold(0, |best, (index, score)| if *score > row[best] { index } else { best }) as u32
}

#[test]
fn off_drafts_nothing_and_on_drafts_once_something_is_read() {
    let off = model(DraftPlacement::Off, false);
    let mut state = off.new_state();
    assert!(!off.drafts());
    off.read(ids(&[1, 2]), &mut state).unwrap();
    assert_eq!(Body::draft(&off, &state, 4, &mut argmax).unwrap(), Vec::<u32>::new());

    let (on, counters) = counted(DraftPlacement::Cpu, false);
    assert!(on.drafts());
    let mut state = on.new_state();
    assert_eq!(Body::draft(&on, &state, 4, &mut argmax).unwrap(), Vec::<u32>::new(), "nothing read");
    on.read(ids(&[1, 2]), &mut state).unwrap();
    let drafted = Body::draft(&on, &state, 4, &mut argmax).unwrap();
    assert_eq!(drafted.len(), on.config().mtp_config.as_ref().unwrap().drafted());
    assert_eq!(drafted, on.draft_with(&state, 4, &mut argmax).unwrap());
    let counts = counters.counts();
    assert_eq!((counts.reads, counts.rows, counts.drafts, counts.drafted), (1, 2, 1, drafted.len()));
}

/// How the wrapper's drafts relate to the known run.
#[derive(Clone, Copy, Debug)]
enum Mode {
    Right,
    RightFor(usize),
    Wrong,
}

/// The Inkling model with a drafter that reads its guesses from `script` (the
/// prompt then the tokens of a run made without drafting). Reads, rows and
/// rewinds are the model's own.
struct Scripted {
    inner: InklingModel,
    script: Vec<u32>,
    mode: Mode,
}

impl Body for Scripted {
    type State = InklingState;
    fn device(&self) -> Device {
        self.inner.device()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn context_window(&self) -> usize {
        self.inner.context_window()
    }
    fn eos_token_ids(&self) -> &[u32] {
        self.inner.eos_token_ids()
    }
    fn new_state(&self) -> InklingState {
        self.inner.new_state()
    }
    fn position(&self, state: &InklingState) -> usize {
        self.inner.position(state)
    }
    fn embed(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        self.inner.embed(ids)
    }
    fn read_embedded(&self, input: Tensor<3>, state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        self.inner.read_embedded(input, state)
    }
    fn image_slot(&self, image: &Image) -> Result<ImageSlot, InferError> {
        self.inner.image_slot(image)
    }
    fn read_prompt(&self, ids: Tensor<2, Int>, images: &[Image], state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        self.inner.read_prompt(ids, images, state)
    }
    fn rewind(&self, state: &mut InklingState, position: usize) -> usize {
        self.inner.rewind(state, position)
    }
    fn read_rows(&self, ids: Tensor<2, Int>, state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        self.inner.read_rows(ids, state)
    }
    fn drafts(&self) -> bool {
        true
    }
    fn draft(&self, state: &InklingState, _anchor: u32, _choose: &mut dyn FnMut(&[f32]) -> u32) -> Result<Vec<u32>, InferError> {
        let at = self.inner.position(state);
        let vocab = self.vocab_size() as u32;
        let block = self.inner.config().mtp_config.as_ref().unwrap().drafted();
        Ok((1..=block)
            .map_while(|j| self.script.get(at + j).map(|&right| (j, right)))
            .map(|(j, right)| match self.mode {
                Mode::Right => right,
                Mode::RightFor(k) if j <= k => right,
                Mode::RightFor(_) | Mode::Wrong => (right + 1) % vocab,
            })
            .collect())
    }
}

/// Drafts that are right make reads drop while the tokens stay those of a
/// run without drafting; wrong or partly right drafts are dropped through the
/// model's rewind. Greedy and seeded, through the plain loop and, at every
/// pause boundary, the provider.
#[test]
fn right_drafts_are_accepted_with_fewer_reads_and_the_same_tokens() {
    let (prompt, _) = reference();
    let off = model(DraftPlacement::Off, false);
    let max_new = 30;
    for seed in [None, Some(7u64)] {
        let picker = || match seed {
            None => TokenPicker::Greedy,
            Some(seed) => TokenPicker::Sampled(Sampler::new(0.85, Some(0.95), seed)),
        };
        let expected = generate_ids_with(&off, &prompt, max_new, off.eos_token_ids(), &mut picker(), &mut |_| std::ops::ControlFlow::Continue(()));
        let script: Vec<u32> = prompt.iter().chain(&expected).copied().collect();
        for mode in [Mode::Right, Mode::RightFor(3), Mode::Wrong] {
            let inner = model(DraftPlacement::Cpu, false);
            let counters = inner.counters();
            let body = Scripted { inner, script: script.clone(), mode };
            let tokens = generate_ids_with(&body, &prompt, max_new, body.eos_token_ids(), &mut picker(), &mut |_| std::ops::ControlFlow::Continue(()));
            assert_eq!(tokens, expected, "{mode:?}, seed {seed:?}");
            let counts = counters.counts();
            // The prompt is one read; every later read commits one token and
            // the drafts accepted after it. The loop reads after each token
            // but the last it may choose.
            let steps = counts.reads - 1;
            let advanced = if tokens.len() == max_new { tokens.len() - 1 } else { tokens.len() };
            println!(
                "scripted {mode:?}, seed {seed:?}: {} tokens, {steps} reads after the prompt ({} rows), {:.2} accepted drafts a read",
                tokens.len(),
                counts.rows - prompt.len(),
                advanced as f64 / steps.max(1) as f64 - 1.0
            );
            match mode {
                Mode::Right => assert_eq!(steps, advanced.div_ceil(8), "eight tokens a read"),
                Mode::RightFor(_) => assert_eq!(steps, advanced.div_ceil(4), "four tokens a read"),
                Mode::Wrong => assert_eq!(steps, advanced, "one token a read"),
            }
        }

        // The provider pauses inside accepted runs and inside dropped ones.
        let off_provider = provider(model(DraftPlacement::Off, false));
        for mode in [Mode::Right, Mode::RightFor(3)] {
            let request = request(words(&prompt), 16, if seed.is_some() { 0.85 } else { 0.0 }, vec![]);
            let made = off_provider.generate_checkpointed(&request, None, &mut |_| Ok(()), &mut || false).unwrap();
            let script: Vec<u32> = prompt.iter().chain(&made.token_ids).copied().collect();
            let scripted = provider(Scripted { inner: model(DraftPlacement::Cpu, false), script, mode });
            let tokens = every_boundary(&off_provider, &scripted, &request);
            println!("scripted provider {mode:?}, seed {seed:?}: {tokens} tokens, every boundary");
        }
    }
}

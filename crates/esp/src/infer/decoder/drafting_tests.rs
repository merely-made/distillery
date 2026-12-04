// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Drafting under exact match commits what a run without drafting does, in
//! every loop, with fewer reads when the drafts are right.

use std::cell::Cell;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use burn::tensor::{Device, Int, Tensor, TensorData};
use tokenizers::Tokenizer;

use super::body::{Body, ImageSlot};
use super::generate::{TokenPicker, generate_ids_with, generate_ids_with_async_controlled};
use super::model::DecoderModel;
use super::model::tests::det_loaded;
use super::provider::DecoderProvider;
use super::sample::Sampler;
use super::test_support::tiny_config;
use crate::infer::image::Image;
use crate::infer::provider::{Acceptance, GenerationCheckpoint, GenerationRequest, InferError, OutputGrammar};
use crate::infer::InferenceProvider;

/// A body whose scores hang on the last two ids read and the position, so a
/// read from a wrong state shows. Its state is the ids read; it rewinds
/// anywhere and reads many ids in one call.
pub(crate) struct Hashed {
    pub vocab: usize,
    pub eos: Vec<u32>,
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Hashed {
    pub(crate) fn row(&self, read: &[u32]) -> Vec<f32> {
        let n = read.len() as u64;
        let last = u64::from(read[read.len() - 1]);
        let before = read.len().checked_sub(2).map_or(4095, |at| u64::from(read[at]));
        (0..self.vocab as u64)
            .map(|id| {
                let h = mix(((last * 4099 + before) * 4099 + n) * 4099 + id);
                (h >> 40) as f32 / (1u64 << 24) as f32 * 6.0 - 3.0
            })
            .collect()
    }

    fn rows(&self, ids: &[u32], state: &mut Vec<u32>) -> Tensor<3> {
        let mut out = Vec::with_capacity(ids.len() * self.vocab);
        for &id in ids {
            state.push(id);
            out.extend(self.row(state));
        }
        Tensor::from_data(TensorData::new(out, [1, ids.len(), self.vocab]), &Device::flex())
    }
}

fn host_ids(t: Tensor<3>) -> Result<Vec<u32>, InferError> {
    let values = t.into_data().try_to_vec::<f32>().map_err(|e| InferError::Backend(e.to_string()))?;
    Ok(values.into_iter().map(|v| v as u32).collect())
}

impl Body for Hashed {
    type State = Vec<u32>;
    fn device(&self) -> Device {
        Device::flex()
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn context_window(&self) -> usize {
        256
    }
    fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }
    fn new_state(&self) -> Vec<u32> {
        Vec::new()
    }
    fn position(&self, state: &Vec<u32>) -> usize {
        state.len()
    }
    fn embed(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        let [rows, seq] = ids.dims();
        ids.float().reshape([rows, seq, 1])
    }
    fn read_embedded(&self, input: Tensor<3>, state: &mut Vec<u32>) -> Result<Tensor<3>, InferError> {
        let ids = host_ids(input)?;
        let rows = self.rows(&ids, state);
        Ok(rows.slice([0..1, ids.len() - 1..ids.len(), 0..self.vocab]))
    }
    fn read_rows(&self, ids: Tensor<2, Int>, state: &mut Vec<u32>) -> Result<Tensor<3>, InferError> {
        let ids = host_ids(self.embed(ids))?;
        Ok(self.rows(&ids, state))
    }
    fn rewind(&self, state: &mut Vec<u32>, position: usize) -> usize {
        state.truncate(position);
        state.len()
    }
}

/// How a scripted drafter guesses.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Mode {
    Right,
    Wrong,
    RightFor(usize),
}

/// Any body with a scripted drafter: `script` is the run's ids (prompt then
/// tokens), and each draft is read from it at its position.
pub(crate) struct Drafting<M> {
    pub inner: M,
    pub script: Vec<u32>,
    pub mode: Option<Mode>,
    pub block: usize,
    /// When false, a rewind starts over, as a body without one does.
    pub rewinds: bool,
    pub reads: AtomicUsize,
    pub drafted: AtomicUsize,
    /// Ids read through `read_rows`.
    pub rows_read: AtomicUsize,
}

pub(crate) fn drafting<M>(inner: M, script: Vec<u32>, mode: Option<Mode>) -> Drafting<M> {
    Drafting { inner, script, mode, block: 7, rewinds: true, reads: AtomicUsize::new(0), drafted: AtomicUsize::new(0), rows_read: AtomicUsize::new(0) }
}

impl<M: Body> Body for Drafting<M> {
    type State = M::State;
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
    fn new_state(&self) -> M::State {
        self.inner.new_state()
    }
    fn position(&self, state: &M::State) -> usize {
        self.inner.position(state)
    }
    fn embed(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        self.inner.embed(ids)
    }
    fn read_embedded(&self, input: Tensor<3>, state: &mut M::State) -> Result<Tensor<3>, InferError> {
        self.reads.fetch_add(1, Relaxed);
        self.inner.read_embedded(input, state)
    }
    fn image_slot(&self, image: &Image) -> Result<ImageSlot, InferError> {
        self.inner.image_slot(image)
    }
    fn read_prompt(&self, ids: Tensor<2, Int>, images: &[Image], state: &mut M::State) -> Result<Tensor<3>, InferError> {
        self.reads.fetch_add(1, Relaxed);
        self.inner.read_prompt(ids, images, state)
    }
    fn rewind(&self, state: &mut M::State, position: usize) -> usize {
        if self.rewinds {
            return self.inner.rewind(state, position);
        }
        *state = self.inner.new_state();
        0
    }
    fn read_rows(&self, ids: Tensor<2, Int>, state: &mut M::State) -> Result<Tensor<3>, InferError> {
        self.reads.fetch_add(1, Relaxed);
        self.rows_read.fetch_add(ids.dims()[1], Relaxed);
        self.inner.read_rows(ids, state)
    }
    fn drafts(&self) -> bool {
        self.mode.is_some()
    }
    fn draft(&self, state: &M::State, _anchor: u32, choose: &mut dyn FnMut(&[f32]) -> u32) -> Result<Vec<u32>, InferError> {
        let Some(mode) = self.mode else { return Ok(Vec::new()) };
        let vocab = self.vocab_size();
        let at = self.inner.position(state);
        let mut out = Vec::new();
        for j in 1..=self.block {
            let Some(&right) = self.script.get(at + j) else { break };
            let wrong = (right + 1) % vocab as u32;
            let guess = match mode {
                Mode::Right => right,
                Mode::Wrong => wrong,
                Mode::RightFor(k) if j <= k => right,
                Mode::RightFor(_) => wrong,
            };
            let mut row = vec![0f32; vocab];
            row[guess as usize] = 1.0;
            out.push(choose(&row));
        }
        self.drafted.fetch_add(out.len(), Relaxed);
        Ok(out)
    }
}

pub(crate) fn words() -> Tokenizer {
    let vocab: Vec<String> = (0..32).map(|i| format!("\"t{i}\": {i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","pre_tokenizer":{{"type":"Whitespace"}},"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        vocab.join(", ")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

pub(crate) fn llama(vocab: usize, window: usize) -> DecoderModel {
    let mut config = tiny_config();
    config.vocab_size = vocab;
    config.max_position_embeddings = window;
    let dev = Device::flex();
    DecoderModel::from_loaded(config.clone(), det_loaded(&config, &dev), &dev)
}

/// A streaming call taking its fragment and token callbacks.
type Streaming<'a> = dyn Fn(&mut dyn FnMut(&str) -> ControlFlow<()>, &mut dyn FnMut(u32)) -> String + 'a;

pub(crate) type Run = (Vec<GenerationCheckpoint>, GenerationCheckpoint);

/// A durable run: every commit and the result, paused once `pause` tokens
/// are committed.
pub(crate) fn run<M: Body>(
    p: &DecoderProvider<M>,
    r: &GenerationRequest,
    resume: Option<&GenerationCheckpoint>,
    pause: Option<usize>,
) -> Result<Run, InferError> {
    let mut commits = Vec::new();
    let n = Cell::new(0);
    let done = p.generate_checkpointed(
        r,
        resume,
        &mut |cp| {
            n.set(cp.token_ids.len());
            commits.push(cp.clone());
            Ok(())
        },
        &mut || pause.is_some_and(|at| n.get() >= at),
    )?;
    Ok((commits, done))
}

/// Checkpoints with the acceptance rule set aside, which is all that differs.
pub(crate) fn plain(mut run: Run) -> Run {
    for cp in run.0.iter_mut().chain([&mut run.1]) {
        cp.acceptance = Acceptance::Off;
    }
    run
}

pub(crate) fn reads<M: Body>(p: &DecoderProvider<Drafting<M>>) -> usize {
    p.model.reads.swap(0, Relaxed)
}

/// For each mode: the drafted run's commits equal the undrafted run's, and so
/// do a pause and resume at every boundary, either provider resuming the
/// other's checkpoint. Returns the reads of the reference and of each mode.
fn check_exact<M: Body>(
    make: &dyn Fn() -> M,
    tokenizer: &dyn Fn() -> Tokenizer,
    r: &GenerationRequest,
) -> Vec<usize> {
    let reference = DecoderProvider::from_parts(drafting(make(), Vec::new(), None), tokenizer(), "t", "t");
    let whole = run(&reference, r, None, None).unwrap();
    let mut counts = vec![reads(&reference)];
    let script = [whole.1.prompt_ids.clone(), whole.1.token_ids.clone()].concat();
    let len = whole.1.token_ids.len();
    for mode in [Mode::Right, Mode::Wrong, Mode::RightFor(2)] {
        let drafted =
            DecoderProvider::from_parts(drafting(make(), script.clone(), Some(mode)), tokenizer(), "t", "t");
        let ran = run(&drafted, r, None, None).unwrap();
        assert_eq!(ran.1.acceptance, Acceptance::Exact);
        assert_eq!(plain(ran), plain(whole.clone()), "{mode:?} {r:?}");
        counts.push(reads(&drafted));
        for at in 0..=len {
            let paused = run(&drafted, r, None, Some(at)).unwrap();
            let paused_ref = run(&reference, r, None, Some(at)).unwrap();
            assert_eq!(plain(paused.clone()), plain(paused_ref.clone()), "{mode:?} pause {at}");
            for (from, by) in [(&paused.1, &drafted), (&paused_ref.1, &drafted)] {
                let resumed = run(by, r, Some(from), None).unwrap();
                assert_eq!(resumed.1.token_ids, whole.1.token_ids, "{mode:?} resume at {at}");
                assert_eq!((resumed.1.text.as_str(), resumed.1.draws), (whole.1.text.as_str(), whole.1.draws));
            }
            let back = run(&reference, r, Some(&paused.1), None).unwrap();
            assert_eq!(plain(back).1, plain(whole.clone()).1, "an exact record resumes with drafting off");
        }
        reads(&drafted);
    }
    reads(&reference);
    counts
}

fn request(prompt: &str, max_tokens: usize, temperature: f32) -> GenerationRequest {
    GenerationRequest { prompt: prompt.into(), max_tokens, temperature, top_p: Some(0.95), seed: Some(42), ..Default::default() }
}

fn json_grammar() -> OutputGrammar {
    OutputGrammar::Sequence {
        items: vec![
            OutputGrammar::Literal { value: "{\"a\":".into() },
            OutputGrammar::JsonString { max_bytes: 10 },
            OutputGrammar::Literal { value: "}".into() },
        ],
    }
}

#[test]
fn exact_match_equals_an_undrafted_run_at_every_pause_boundary() {
    let hashed = || Hashed { vocab: 32, eos: vec![] };
    let tiny = || llama(32, 16);
    for temperature in [0.0, 0.85] {
        let r = request("t1 t5", 9, temperature);
        let counts = check_exact(&hashed, &words, &r);
        assert_eq!(counts[0], 9, "one prompt read, then one read a token");
        assert_eq!(counts[1], 2, "right drafts: the prompt, then one read of 8");
        assert!(counts[3] < counts[0], "right for two: {counts:?}");
        let counts = check_exact(&tiny, &words, &r);
        assert_eq!((counts[0], counts[1]), (9, 2), "llama: {counts:?}");
    }
}

#[test]
fn exact_match_holds_under_a_grammar_with_forced_tokens() {
    let hashed = || Hashed { vocab: 256, eos: vec![] };
    let tiny = || llama(256, 128);
    for temperature in [0.0, 0.85] {
        let mut r = request("x", 40, temperature);
        r.output_grammar = Some(json_grammar());
        let counts = check_exact(&hashed, &super::constraint::tests::tokenizer, &r);
        assert!(counts[1] < counts[0], "{counts:?}");
        check_exact(&tiny, &super::constraint::tests::tokenizer, &r);
    }
}

/// EOS and a stop string inside a run of accepted drafts end the run where
/// the undrafted one ends; drafts read past them are dropped.
#[test]
fn eos_and_stop_strings_inside_an_accepted_run() {
    for temperature in [0.0, 0.85] {
        let r = request("t1 t5", 12, temperature);
        let open = DecoderProvider::from_parts(Hashed { vocab: 32, eos: vec![] }, words(), "t", "t");
        let free = open.generate_checkpointed(&r, None, &mut |_| Ok(()), &mut || false).unwrap();
        let script = [free.prompt_ids.clone(), free.token_ids.clone()].concat();
        let at = (2..free.token_ids.len()).find(|&i| !free.token_ids[..i].contains(&free.token_ids[i])).unwrap();
        let eos = vec![free.token_ids[at]];
        let reference = DecoderProvider::from_parts(Hashed { vocab: 32, eos: eos.clone() }, words(), "t", "t");
        let drafted =
            DecoderProvider::from_parts(drafting(Hashed { vocab: 32, eos }, script.clone(), Some(Mode::Right)), words(), "t", "t");
        let want = plain(run(&reference, &r, None, None).unwrap());
        assert_eq!(want.1.token_ids, free.token_ids[..at]);
        assert_eq!(plain(run(&drafted, &r, None, None).unwrap()), want);
        if at < 8 {
            assert_eq!(reads(&drafted), 2, "the eos was a read draft");
        }

        let mut stopped = r.clone();
        stopped.stop = vec![format!("t{}", free.token_ids[at])];
        let reference = DecoderProvider::from_parts(Hashed { vocab: 32, eos: vec![] }, words(), "t", "t");
        let drafted =
            DecoderProvider::from_parts(drafting(Hashed { vocab: 32, eos: vec![] }, script, Some(Mode::Right)), words(), "t", "t");
        let want = plain(run(&reference, &stopped, None, None).unwrap());
        assert_eq!(plain(run(&drafted, &stopped, None, None).unwrap()), want);
        let streamed = |p: &Streaming| {
            let (mut fragments, mut ids) = (Vec::new(), Vec::new());
            let text = p(&mut |f| {
                fragments.push(f.to_string());
                ControlFlow::Continue(())
            }, &mut |id| ids.push(id));
            (text, fragments, ids)
        };
        let a = streamed(&|f, t| reference.generate_streaming_observed(&stopped, f, t).unwrap().text);
        let b = streamed(&|f, t| drafted.generate_streaming_observed(&stopped, f, t).unwrap().text);
        let c = streamed(&|f, t| pollster::block_on(drafted.generate_streaming_observed_async(&stopped, f, t)).unwrap().text);
        assert_eq!(a, b);
        assert_eq!(a, c);
        assert_eq!(a.0, want.1.text);
    }
}

/// `max_new` inside a block: drafts are read only for tokens the loop may
/// still choose.
#[test]
fn drafts_stop_at_the_token_limit() {
    let r = request("t1 t5", 5, 0.0);
    let reference = DecoderProvider::from_parts(Hashed { vocab: 32, eos: vec![] }, words(), "t", "t");
    let want = run(&reference, &r, None, None).unwrap();
    let script = [want.1.prompt_ids.clone(), want.1.token_ids.clone(), vec![3; 8]].concat();
    let drafted = DecoderProvider::from_parts(drafting(Hashed { vocab: 32, eos: vec![] }, script, Some(Mode::Right)), words(), "t", "t");
    assert_eq!(plain(run(&drafted, &r, None, None).unwrap()), plain(want));
    assert_eq!(drafted.model.rows_read.load(Relaxed), 4, "the first token and room for three drafts");
    assert_eq!(reads(&drafted), 2);
}

/// The plain loop: same tokens and callbacks; a break inside an accepted run
/// stops at the same token; a body that cannot rewind starts over and still
/// commits the same tokens.
#[test]
fn the_plain_and_async_loops_draft_by_exact_match() {
    let body = || Hashed { vocab: 32, eos: vec![] };
    let prompt = [1u32, 5];
    for temperature in [0.0f32, 0.85] {
        let picker = || if temperature == 0.0 { TokenPicker::Greedy } else { TokenPicker::Sampled(Sampler::new(temperature, Some(0.95), 9)) };
        let go = |model: &dyn Fn() -> Drafting<Hashed>, stop_after: usize| {
            let m = model();
            let mut seen = Vec::new();
            let out = generate_ids_with(&m, &prompt, 10, &[], &mut picker(), &mut |t| {
                seen.push(t);
                if seen.len() == stop_after { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
            });
            (out, seen, m.reads.load(Relaxed))
        };
        let (want, _, undrafted) = go(&|| drafting(body(), vec![], None), 0);
        let script = [prompt.to_vec(), want.clone()].concat();
        for mode in [Mode::Right, Mode::Wrong, Mode::RightFor(3)] {
            for rewinds in [true, false] {
                let model = || Drafting { rewinds, ..drafting(body(), script.clone(), Some(mode)) };
                let (out, seen, n) = go(&model, 0);
                assert_eq!((&out, &seen), (&want, &want), "{mode:?} rewinds {rewinds}");
                if matches!(mode, Mode::Right) {
                    assert!(n < undrafted, "{n} reads against {undrafted}");
                }
                let (out, seen, _) = go(&model, 4);
                assert_eq!((out, seen), (want[..4].to_vec(), want[..4].to_vec()));

                let m = model();
                let observed = Cell::new(0usize);
                let outcome = pollster::block_on(generate_ids_with_async_controlled(
                    &m,
                    &prompt,
                    10,
                    &[],
                    &mut picker(),
                    &mut || observed.get() == 3,
                    &mut |_| {
                        observed.set(observed.get() + 1);
                        ControlFlow::Continue(())
                    },
                ))
                .unwrap();
                assert!(outcome.cancelled);
                assert_eq!(outcome.token_ids, want[..3]);
                let whole = pollster::block_on(generate_ids_with_async_controlled(
                    &model(), &prompt, 10, &[], &mut picker(), &mut || false, &mut |_| ControlFlow::Continue(()),
                ))
                .unwrap();
                assert_eq!(whole.token_ids, want);
            }
        }
    }
}

/// A non-finite row anywhere in a verified block is recomputed from the
/// committed prefix with the drafts dropped, and the run equals an undrafted
/// one.
#[test]
fn score_recovery_inside_a_verified_block() {
    let tokenizer = super::constraint::tests::tokenizer;
    for temperature in [0.0, 0.7] {
        let mut r = request("x", 40, temperature);
        r.output_grammar = Some(json_grammar());
        let reference = DecoderProvider::from_parts(Hashed { vocab: 256, eos: vec![] }, tokenizer(), "t", "t");
        let want = run(&reference, &r, None, None).unwrap();
        let script = [want.1.prompt_ids.clone(), want.1.token_ids.clone()].concat();
        for mode in [Mode::Right, Mode::RightFor(2)] {
            let drafted = DecoderProvider::from_parts(drafting(Hashed { vocab: 256, eos: vec![] }, script.clone(), Some(mode)), tokenizer(), "t", "t");
            for at in 0..want.1.token_ids.len() {
                drafted.score_faults.lock().unwrap().insert(at, vec![f32::NAN; 256]);
                let got = run(&drafted, &r, None, None).unwrap();
                assert_eq!(plain(got), plain(want.clone()), "{mode:?} fault at {at}");
                // A fault at a forced token is never read.
                drafted.score_faults.lock().unwrap().clear();
            }
            let health = drafted.score_health();
            assert!(health.prefix_recomputations >= 3, "{health:?}");
            assert_eq!(health.failed_recoveries, 0);
        }
    }
}

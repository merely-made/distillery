// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Rejection sampling in the shared step (inkling-body D48, D49): seeded
//! runs repeat, a pause anywhere resumes to the same tokens, the committed
//! tokens follow the main model's distribution whatever the drafter, and the
//! events the exact-match step handles end a step the same way.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use burn::tensor::{Device, Int, Tensor, TensorData};

use super::body::Body;
use super::drafting_tests::{Hashed, Run, llama, run, words};
use super::generate::{TokenPicker, try_generate_ids_with};
use super::provider::DecoderProvider;
use super::rejection_step::host_rows;
use super::sample::{Sampler, SplitMix64};
use crate::infer::image::Image;
use crate::infer::provider::{Acceptance, GenerationCheckpoint, GenerationRequest, InferError};

/// How the test drafter's row stands to the main model's row.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    /// The main model's own row: every draft is kept.
    Equal,
    /// The main row with small noise.
    Close,
    /// Noise unrelated to the main row.
    Far,
    /// Peaked on the main row's least likely id.
    Wrong,
}

/// Any body with a drafter shaped from the main model: its state keeps the
/// ids read, and a draft reads them again into a fresh state to see the
/// main model's rows.
pub(crate) struct Shadow<M> {
    pub inner: M,
    pub kind: Kind,
    pub block: usize,
    /// Reads the loop asked for, the drafter's own not counted.
    pub reads: AtomicUsize,
}

pub(crate) fn shadow<M>(inner: M, kind: Kind) -> Shadow<M> {
    Shadow { inner, kind, block: 4, reads: AtomicUsize::new(0) }
}

fn ids_of(ids: &Tensor<2, Int>) -> Vec<u32> {
    ids.clone().float().into_data().try_to_vec::<f32>().unwrap().into_iter().map(|v| v as u32).collect()
}

fn tensor(ids: &[u32]) -> Tensor<2, Int> {
    let data: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
    Tensor::from_data(TensorData::new(data, [1, ids.len()]), &Device::flex())
}

fn noise(salt: u64, id: usize) -> f32 {
    let z = SplitMix64::stream(salt, 0x5eed, id as u64).next_u64();
    (z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
}

pub(crate) fn shape(kind: Kind, main: &[f32], salt: u64) -> Vec<f32> {
    match kind {
        Kind::Equal => main.to_vec(),
        Kind::Close => main.iter().enumerate().map(|(id, v)| v + 0.3 * noise(salt, id)).collect(),
        Kind::Far => (0..main.len()).map(|id| 3.0 * noise(salt, id)).collect(),
        Kind::Wrong => {
            let low = super::drafting::argmax(&main.iter().map(|v| -v).collect::<Vec<_>>()) as usize;
            let top = main.iter().copied().fold(f32::MIN, f32::max);
            main.iter().enumerate().map(|(id, &v)| if id == low { top + 8.0 } else { v }).collect()
        },
    }
}

impl<M: Body> Body for Shadow<M> {
    type State = (M::State, Vec<u32>);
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
    fn new_state(&self) -> Self::State {
        (self.inner.new_state(), Vec::new())
    }
    fn position(&self, state: &Self::State) -> usize {
        self.inner.position(&state.0)
    }
    fn embed(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        self.inner.embed(ids)
    }
    fn read_embedded(&self, input: Tensor<3>, state: &mut Self::State) -> Result<Tensor<3>, InferError> {
        self.inner.read_embedded(input, &mut state.0)
    }
    fn read(&self, ids: Tensor<2, Int>, state: &mut Self::State) -> Result<Tensor<3>, InferError> {
        self.reads.fetch_add(1, Relaxed);
        state.1.extend(ids_of(&ids));
        self.inner.read(ids, &mut state.0)
    }
    fn read_prompt(&self, ids: Tensor<2, Int>, images: &[Image], state: &mut Self::State) -> Result<Tensor<3>, InferError> {
        self.reads.fetch_add(1, Relaxed);
        state.1.extend(ids_of(&ids));
        self.inner.read_prompt(ids, images, &mut state.0)
    }
    fn read_rows(&self, ids: Tensor<2, Int>, state: &mut Self::State) -> Result<Tensor<3>, InferError> {
        self.reads.fetch_add(1, Relaxed);
        state.1.extend(ids_of(&ids));
        self.inner.read_rows(ids, &mut state.0)
    }
    fn rewind(&self, state: &mut Self::State, position: usize) -> usize {
        let at = self.inner.rewind(&mut state.0, position);
        state.1.truncate(at);
        at
    }
    fn drafts(&self) -> bool {
        true
    }
    fn draft(&self, state: &Self::State, anchor: u32, choose: &mut dyn FnMut(&[f32]) -> u32) -> Result<Vec<u32>, InferError> {
        let mut ids = state.1.clone();
        ids.push(anchor);
        let mut fresh = self.inner.new_state();
        let mut rows = host_rows(self.inner.read_prompt(tensor(&ids), &[], &mut fresh)?)?;
        let mut out = Vec::new();
        for j in 0..self.block {
            let main = rows.pop().unwrap();
            let id = choose(&shape(self.kind, &main, (ids.len() + j) as u64));
            out.push(id);
            if j + 1 < self.block {
                rows = host_rows(self.inner.read(tensor(&[id]), &mut fresh)?)?;
            }
        }
        Ok(out)
    }
}

fn rejecting(max_tokens: usize) -> GenerationRequest {
    GenerationRequest {
        prompt: "t1 t5".into(),
        max_tokens,
        temperature: 0.85,
        top_p: Some(0.95),
        seed: Some(42),
        acceptance: Some(Acceptance::Rejection),
        ..Default::default()
    }
}

fn provider<M: Body>(inner: M, kind: Kind) -> DecoderProvider<Shadow<M>> {
    DecoderProvider::from_parts(shadow(inner, kind), words(), "t", "t")
}

/// A run repeats; a pause at every boundary, inside steps too, resumes to
/// the uninterrupted run, commit for commit; the step start is set only
/// while a step is committing.
fn check_pauses<M: Body>(p: &DecoderProvider<Shadow<M>>, r: &GenerationRequest) -> usize {
    let whole = run(p, r, None, None).unwrap();
    assert_eq!(run(p, r, None, None).unwrap(), whole, "a seeded run repeats");
    let (commits, done) = &whole;
    assert_eq!((done.acceptance, done.complete, done.step_start), (Acceptance::Rejection, true, None));
    assert_eq!(done.draws, done.token_ids.len() as u64, "one sampling position a token");
    let len = done.token_ids.len();
    let mut inside = 0;
    for at in 0..=len {
        let paused: Run = run(p, r, None, Some(at)).unwrap();
        assert_eq!(paused.1.token_ids, done.token_ids[..at], "pause {at}");
        if let Some(start) = paused.1.step_start {
            assert!(start >= 1 && start < at, "start {start} at {at}");
            inside += 1;
        }
        let resumed = run(p, r, Some(&paused.1), None).unwrap();
        assert_eq!(resumed.1, *done, "resume at {at}");
        if at < len {
            assert_eq!(resumed.0, commits[at..], "commits after a resume at {at}");
        }
    }
    inside
}

#[test]
fn rejection_repeats_and_resumes_from_every_boundary() {
    for kind in [Kind::Equal, Kind::Close, Kind::Wrong] {
        let hashed = provider(Hashed { vocab: 32, eos: vec![] }, kind);
        let inside = check_pauses(&hashed, &rejecting(9));
        if matches!(kind, Kind::Equal) {
            assert!(inside >= 4, "pauses inside steps: {inside}");
        }
        check_pauses(&provider(llama(32, 16), kind), &rejecting(9));
    }
    // A different seed gives a different run: the streams follow the seed.
    let p = provider(Hashed { vocab: 32, eos: vec![] }, Kind::Close);
    let a = run(&p, &rejecting(9), None, None).unwrap().1.token_ids.clone();
    let b = run(&p, &GenerationRequest { seed: Some(43), ..rejecting(9) }, None, None).unwrap().1.token_ids.clone();
    assert_ne!(a, b);
}

/// Equal rows keep every draft: nine tokens in three reads (the prompt, a
/// block of four and a bonus, a block of two and a bonus) against nine. A
/// drafter that is always wrong still gives a full, valid run.
#[test]
fn an_equal_drafter_keeps_every_draft_and_a_wrong_one_still_runs() {
    let equal = provider(Hashed { vocab: 32, eos: vec![] }, Kind::Equal);
    let done = run(&equal, &rejecting(9), None, None).unwrap().1;
    assert_eq!((done.token_ids.len(), equal.model.reads.load(Relaxed)), (9, 3));
    let wrong = provider(Hashed { vocab: 32, eos: vec![] }, Kind::Wrong);
    let done = run(&wrong, &rejecting(9), None, None).unwrap().1;
    assert_eq!(done.token_ids.len(), 9);
    assert!(done.token_ids.iter().all(|&id| id < 32));
    assert!(wrong.model.reads.load(Relaxed) > 3, "refused drafts read more");
    let equal = provider(llama(32, 16), Kind::Equal);
    let done = run(&equal, &rejecting(9), None, None).unwrap().1;
    assert_eq!((done.token_ids.len(), equal.model.reads.load(Relaxed)), (9, 3));
}

/// P(token at each of the first four positions) from the main model alone,
/// by enumerating every path.
fn exact_marginals(body: &Hashed, sampler: &Sampler, prompt: &[u32], depth: usize) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; body.vocab]; depth];
    let mut paths = vec![(prompt.to_vec(), 1.0f64)];
    for marginal in out.iter_mut() {
        let mut next = Vec::new();
        for (ids, weight) in paths {
            let p = sampler.probabilities(&body.row(&ids));
            for (id, &pi) in p.iter().enumerate() {
                marginal[id] += weight * f64::from(pi);
                let mut longer = ids.clone();
                longer.push(id as u32);
                next.push((longer, weight * f64::from(pi)));
            }
        }
        paths = next;
    }
    out
}

/// Over 3000 seeds on a vocabulary of 4, the committed token at each of the
/// first four positions is distributed as the main model's, within 0.045
/// (five standard errors at 0.5), for a drafter that is close, far, or
/// peaked on the wrong id. Drafts taken unchecked would miss by more.
#[test]
fn committed_tokens_follow_the_main_model_whatever_the_drafter() {
    let (vocab, depth, trials, tolerance) = (4, 4, 3000, 0.045);
    let prompt = [1u32, 2];
    let body = Hashed { vocab, eos: vec![] };
    let sampler = Sampler::new(1.0, None, 0);
    let want = exact_marginals(&body, &sampler, &prompt, depth);
    for kind in [Kind::Close, Kind::Far, Kind::Wrong] {
        let model = shadow(Hashed { vocab, eos: vec![] }, kind);
        let mut seen = vec![vec![0usize; vocab]; depth];
        for seed in 0..trials as u64 {
            let mut picker = TokenPicker::Sampled(Sampler::new(1.0, None, seed));
            let ids = try_generate_ids_with(&model, &prompt, depth, &[], &[], &mut picker, Acceptance::Rejection, &mut |_| {
                ControlFlow::Continue(())
            })
            .unwrap();
            assert_eq!(ids.len(), depth);
            for (at, &id) in ids.iter().enumerate() {
                seen[at][id as usize] += 1;
            }
        }
        for (at, (want, seen)) in want.iter().zip(&seen).enumerate() {
            for id in 0..vocab {
                let got = seen[id] as f64 / trials as f64;
                assert!((want[id] - got).abs() < tolerance, "{kind:?} position {at} id {id}: {} against {got}", want[id]);
            }
        }
        // The control: the drafter's own first draft is far from p.
        if !matches!(kind, Kind::Close) {
            let mut drafted = vec![0.0f64; vocab];
            for (t0, &w) in want[0].iter().enumerate() {
                let ids = [prompt.to_vec(), vec![t0 as u32]].concat();
                let q = sampler.probabilities(&shape(kind, &body.row(&ids), ids.len() as u64));
                for (id, &qi) in q.iter().enumerate() {
                    drafted[id] += w * f64::from(qi);
                }
            }
            let gap = drafted.iter().zip(&want[1]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(gap > 2.0 * tolerance, "{kind:?}: the drafts alone miss by only {gap}");
        }
    }
}

/// The first index whose token is committed inside a step (the commit
/// holding `at` tokens names a step start) and whose text appears in no
/// earlier token's. Commit `i` holds `i` tokens.
fn first_inside_step(commits: &[GenerationCheckpoint], tokens: &[u32]) -> usize {
    let word = |t: u32| format!("t{t}");
    (2..tokens.len())
        .find(|&at| commits[at].step_start.is_some() && !tokens[..at].iter().any(|&t| word(t).contains(&word(tokens[at]))))
        .expect("a token first committed inside a step")
}

/// An end token, a stop string, the token limit and a callback break inside
/// a step end the run there; the plain, async and durable loops agree.
#[test]
fn events_inside_a_rejection_step() {
    let r = rejecting(12);
    let free = run(&provider(Hashed { vocab: 32, eos: vec![] }, Kind::Equal), &r, None, None).unwrap();
    let tokens = free.1.token_ids.clone();
    let at = first_inside_step(&free.0, &tokens);

    let eos = provider(Hashed { vocab: 32, eos: vec![tokens[at]] }, Kind::Equal);
    let ended = run(&eos, &r, None, None).unwrap().1;
    assert_eq!((ended.token_ids.as_slice(), ended.complete, ended.draws), (&tokens[..at], true, at as u64 + 1));

    let p = provider(Hashed { vocab: 32, eos: vec![] }, Kind::Equal);
    let stopped = GenerationRequest { stop: vec![format!("t{}", tokens[at])], ..r.clone() };
    let cut = run(&p, &stopped, None, None).unwrap().1;
    assert_eq!((cut.token_ids.as_slice(), cut.complete, cut.step_start), (&tokens[..=at], true, None));
    assert!(!cut.text.contains(&stopped.stop[0]));
    let streamed = p.generate_streaming_observed(&stopped, &mut |_| ControlFlow::Continue(()), &mut |_| {}).unwrap();
    assert_eq!((streamed.token_ids.as_slice(), streamed.text.as_str()), (cut.token_ids.as_slice(), cut.text.as_str()));
    let (mut fragment, mut token) = (|_: &str| ControlFlow::Continue(()), |_: u32| {});
    let awaited = pollster::block_on(p.generate_streaming_observed_async(&stopped, &mut fragment, &mut token)).unwrap();
    assert_eq!(awaited.token_ids, cut.token_ids);

    // The limit lands inside a step: the step is cut to the room left.
    let limited = run(&p, &rejecting(at + 1), None, None).unwrap().1;
    assert_eq!((limited.token_ids.len(), limited.complete, limited.step_start), (at + 1, true, None));
    assert_eq!(limited.token_ids[..at], tokens[..at]);
    check_pauses(&p, &rejecting(at + 1));

    // A callback break stops after the token it saw.
    let seen = std::cell::Cell::new(0);
    let broke = p
        .generate_streaming_observed(
            &r,
            &mut |_| if seen.get() == at { ControlFlow::Break(()) } else { ControlFlow::Continue(()) },
            &mut |_| seen.set(seen.get() + 1),
        )
        .unwrap();
    assert!(broke.stopped_by_callback);
    assert_eq!(broke.token_ids, tokens[..at]);
    let whole = p.generate_streaming_observed(&r, &mut |_| ControlFlow::Continue(()), &mut |_| {}).unwrap();
    assert_eq!(whole.token_ids, tokens, "the plain loop commits what the durable one does");
    let observed = std::cell::Cell::new(0);
    let cancelled = pollster::block_on(p.generate_streaming_observed_async_controlled(
        &r,
        &mut |_| ControlFlow::Continue(()),
        &mut |_| observed.set(observed.get() + 1),
        &mut || observed.get() == at,
    ))
    .unwrap();
    assert!(cancelled.cooperatively_cancelled);
    assert_eq!(cancelled.token_ids, tokens[..at]);
}

/// A non-finite row anywhere in a step reads the step again from its start
/// and the run is unchanged; a second one fails before any token from it.
#[test]
fn a_non_finite_row_inside_a_rejection_step() {
    let r = rejecting(9);
    for kind in [Kind::Equal, Kind::Close] {
        let p = provider(Hashed { vocab: 32, eos: vec![] }, kind);
        let whole = run(&p, &r, None, None).unwrap();
        for at in 1..9 {
            p.score_faults.lock().unwrap().insert(at, vec![f32::NAN; 32]);
            assert_eq!(run(&p, &r, None, None).unwrap(), whole, "{kind:?} fault at {at}");
            assert!(p.score_faults.lock().unwrap().is_empty(), "the row at {at} was read");
        }
        let health = p.score_health();
        assert_eq!((health.prefix_recomputations, health.failed_recoveries), (8, 0));
        p.score_faults.lock().unwrap().extend([(2, vec![f32::NAN; 32]), (7, vec![f32::NAN; 32])]);
        let failed = run(&p, &r, None, None);
        assert!(matches!(failed, Err(InferError::Backend(_))), "{failed:?}");
        assert_eq!(p.score_health().failed_recoveries, 1);
    }
}

/// Greedy and constrained requests under rejection run by exact match in
/// every loop and name exact in the record.
#[test]
fn greedy_runs_under_rejection_in_every_loop() {
    let p = provider(Hashed { vocab: 32, eos: vec![] }, Kind::Close);
    let greedy = GenerationRequest { temperature: 0.0, ..rejecting(9) };
    let off = GenerationRequest { acceptance: Some(Acceptance::Off), ..greedy.clone() };
    let want = run(&p, &off, None, None).unwrap().1;
    let got = run(&p, &greedy, None, None).unwrap().1;
    assert_eq!((got.acceptance, &got.token_ids), (Acceptance::Exact, &want.token_ids));
    let streamed = p.generate_streaming_observed(&greedy, &mut |_| ControlFlow::Continue(()), &mut |_| {}).unwrap();
    assert_eq!(streamed.token_ids, want.token_ids);
    let (mut fragment, mut token) = (|_: &str| ControlFlow::Continue(()), |_: u32| {});
    let awaited = pollster::block_on(p.generate_streaming_observed_async(&greedy, &mut fragment, &mut token)).unwrap();
    assert_eq!(awaited.token_ids, want.token_ids);
}

/// A checkpoint whose step does not redo as recorded is refused: a changed
/// token inside the step, a start outside the tokens, a start under exact.
#[test]
fn a_tampered_step_is_refused_on_resume() {
    let p = provider(Hashed { vocab: 32, eos: vec![] }, Kind::Equal);
    let r = rejecting(9);
    let paused = run(&p, &r, None, Some(4)).unwrap().1;
    let start = paused.step_start.expect("paused inside a step");
    assert!(run(&p, &r, Some(&paused), None).is_ok());

    let mut changed = paused.clone();
    let last = changed.token_ids.len() - 1;
    assert!(last >= start);
    changed.token_ids[last] = (changed.token_ids[last] + 1) % 32;
    changed.text = p.decode(&changed.token_ids).unwrap();
    match run(&p, &r, Some(&changed), None) {
        Err(InferError::InvalidRequest(message)) => assert!(message.contains("redone rejection step"), "{message}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
    for bad in [Some(0), Some(paused.token_ids.len()), Some(99)] {
        let mut moved = paused.clone();
        moved.step_start = bad;
        assert!(matches!(run(&p, &r, Some(&moved), None), Err(InferError::InvalidRequest(_))), "{bad:?}");
    }
    let exact = GenerationRequest { acceptance: Some(Acceptance::Exact), ..r.clone() };
    let mut relabelled = paused.clone();
    relabelled.acceptance = Acceptance::Exact;
    assert!(matches!(run(&p, &exact, Some(&relabelled), None), Err(InferError::InvalidRequest(_))));

    // The step start survives JSON and an old checkpoint without it reads.
    let json = serde_json::to_value(&paused).unwrap();
    assert_eq!(json["step_start"], start);
    let at_boundary = run(&p, &r, None, Some(1)).unwrap().1;
    assert!(serde_json::to_value(&at_boundary).unwrap().get("step_start").is_none());
}

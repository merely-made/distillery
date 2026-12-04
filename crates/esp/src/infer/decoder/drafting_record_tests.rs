// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The acceptance rule in requests and records (inkling-body D44 to D46).

use std::ops::ControlFlow;

use super::drafting_tests::{Drafting, Hashed, Mode, drafting, reads, words};
use super::provider::DecoderProvider;
use crate::infer::InferenceProvider;
use crate::infer::provider::{Acceptance, GenerationCheckpoint, GenerationRequest, InferError, OutputGrammar};

fn request(temperature: f32) -> GenerationRequest {
    GenerationRequest { prompt: "t1 t5".into(), max_tokens: 9, temperature, seed: Some(42), ..Default::default() }
}

/// A drafting provider whose drafts are always right, and the undrafted run.
fn right(r: &GenerationRequest) -> (DecoderProvider<Drafting<Hashed>>, GenerationCheckpoint) {
    right_over(r, 32, words)
}

fn right_over(
    r: &GenerationRequest,
    vocab: usize,
    tokenizer: fn() -> tokenizers::Tokenizer,
) -> (DecoderProvider<Drafting<Hashed>>, GenerationCheckpoint) {
    let reference = DecoderProvider::from_parts(Hashed { vocab, eos: vec![] }, tokenizer(), "t", "t");
    let undrafted = GenerationRequest { acceptance: None, ..r.clone() };
    let whole = reference.generate_checkpointed(&undrafted, None, &mut |_| Ok(()), &mut || false).unwrap();
    let script = [whole.prompt_ids.clone(), whole.token_ids.clone()].concat();
    let body = drafting(Hashed { vocab, eos: vec![] }, script, Some(Mode::Right));
    (DecoderProvider::from_parts(body, tokenizer(), "t", "t"), whole)
}

fn plain_provider() -> DecoderProvider<Hashed> {
    DecoderProvider::from_parts(Hashed { vocab: 32, eos: vec![] }, words(), "t", "t")
}

fn refused_as(result: Result<impl std::fmt::Debug, InferError>, feature: &str) {
    match result {
        Err(InferError::Unsupported { feature: named, .. }) if named == feature => {},
        other => panic!("expected an {feature} refusal, got {other:?}"),
    }
}

#[test]
fn the_record_always_names_the_rule_and_old_records_read_as_off() {
    let (drafted, _) = right(&request(0.0));
    let cp = drafted.generate_checkpointed(&request(0.0), None, &mut |_| Ok(()), &mut || false).unwrap();
    let mut json: serde_json::Value = serde_json::to_value(&cp).unwrap();
    assert_eq!(json["acceptance"], "exact");
    json.as_object_mut().unwrap().remove("acceptance");
    let old: GenerationCheckpoint = serde_json::from_value(json).unwrap();
    assert_eq!(old.acceptance, Acceptance::Off);

    let off = plain_provider().generate_checkpointed(&request(0.0), None, &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!(serde_json::to_value(&off).unwrap()["acceptance"], "off");

    let unset = serde_json::to_value(request(0.0)).unwrap();
    assert!(unset.get("acceptance").is_none(), "a request naming no rule serializes as before");
    let set = GenerationRequest { acceptance: Some(Acceptance::Rejection), ..request(0.0) };
    let json = serde_json::to_value(&set).unwrap();
    assert_eq!(json["acceptance"], "rejection");
    assert_eq!(serde_json::from_value::<GenerationRequest>(json).unwrap(), set);

    use Acceptance::{Exact, Off, Rejection};
    for (a, b, ok) in [(Off, Exact, true), (Exact, Off, true), (Off, Off, true), (Rejection, Rejection, true), (Rejection, Exact, false), (Off, Rejection, false), (Exact, Rejection, false)] {
        assert_eq!(a.replays_as(b), ok, "{a:?} as {b:?}");
    }
}

#[test]
fn off_and_exact_replay_each_other_and_rejection_only_itself() {
    let r = GenerationRequest { acceptance: Some(Acceptance::Exact), ..request(0.85) };
    let (drafted, whole) = right(&r);
    let n = std::cell::Cell::new(0);
    let paused = drafted
        .generate_checkpointed(&r, None, &mut |cp| { n.set(cp.token_ids.len()); Ok(()) }, &mut || n.get() >= 3)
        .unwrap();
    assert_eq!(paused.acceptance, Acceptance::Exact);

    // The request's own rule may move between off and exact on resume.
    let off = GenerationRequest { acceptance: Some(Acceptance::Off), ..r.clone() };
    let resumed = drafted.generate_checkpointed(&off, Some(&paused), &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!((resumed.token_ids.clone(), resumed.acceptance), (whole.token_ids.clone(), Acceptance::Off));
    let resumed = plain_provider().generate_checkpointed(&request(0.85), Some(&paused), &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!(resumed.token_ids, whole.token_ids);

    let mut rejected = paused.clone();
    rejected.acceptance = Acceptance::Rejection;
    for (provider_request, label) in [(&r, "exact"), (&off, "off")] {
        let produced = std::cell::Cell::new(false);
        let result = drafted.generate_checkpointed(provider_request, Some(&rejected), &mut |_| { produced.set(true); Ok(()) }, &mut || false);
        assert!(matches!(result, Err(InferError::InvalidRequest(_))), "{label}: {result:?}");
        assert!(!produced.get(), "refused before any commit");
    }
    let result = plain_provider().generate_checkpointed(&request(0.85), Some(&rejected), &mut |_| Ok(()), &mut || false);
    assert!(matches!(result, Err(InferError::InvalidRequest(_))), "{result:?}");

    // A sampled, unconstrained run under rejection runs and names the rule;
    // a rejection record resumes under it.
    let asked = GenerationRequest { acceptance: Some(Acceptance::Rejection), ..r };
    let ran = drafted.generate_checkpointed(&asked, None, &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!((ran.acceptance, ran.token_ids.len(), ran.draws), (Acceptance::Rejection, 9, 9));
    let resumed = drafted.generate_checkpointed(&asked, Some(&rejected), &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!((resumed.acceptance, resumed.token_ids.len()), (Acceptance::Rejection, 9));
}

#[test]
fn constrained_and_greedy_runs_under_rejection_are_checked_by_exact_match() {
    let grammar = OutputGrammar::Sequence {
        items: vec![OutputGrammar::Literal { value: "{\"a\":".into() }, OutputGrammar::JsonString { max_bytes: 8 }],
    };
    let constrained = GenerationRequest { prompt: "x".into(), max_tokens: 30, output_grammar: Some(grammar), ..request(0.85) };
    let bytes: fn() -> tokenizers::Tokenizer = super::constraint::tests::tokenizer;
    for (r, vocab, tokenizer) in [
        (GenerationRequest { acceptance: Some(Acceptance::Rejection), ..constrained }, 256, bytes),
        (GenerationRequest { acceptance: Some(Acceptance::Rejection), ..request(0.0) }, 32, words as fn() -> _),
    ] {
        let (drafted, whole) = right_over(&r, vocab, tokenizer);
        let cp = drafted.generate_checkpointed(&r, None, &mut |_| Ok(()), &mut || false).unwrap();
        assert_eq!(cp.acceptance, Acceptance::Exact, "the record names the rule that ran");
        assert_eq!(cp.token_ids, whole.token_ids);
        let by_default = drafted.with_acceptance(Acceptance::Rejection);
        let unnamed = GenerationRequest { acceptance: None, ..r };
        let cp = by_default.generate_checkpointed(&unnamed, None, &mut |_| Ok(()), &mut || false).unwrap();
        assert_eq!(cp.acceptance, Acceptance::Exact);
    }
}

#[test]
fn asking_to_draft_on_a_body_that_cannot_is_refused() {
    for rule in [Acceptance::Exact, Acceptance::Rejection] {
        let asked = GenerationRequest { acceptance: Some(rule), ..request(0.85) };
        let provider = plain_provider();
        refused_as(provider.generate_checkpointed(&asked, None, &mut |_| Ok(()), &mut || false), "drafting");
        refused_as(provider.generate_streaming_observed(&asked, &mut |_| ControlFlow::Continue(()), &mut |_| {}), "drafting");
        let (mut fragment, mut token) = (|_: &str| ControlFlow::Continue(()), |_: u32| {});
        refused_as(pollster::block_on(provider.generate_streaming_observed_async(&asked, &mut fragment, &mut token)), "drafting");

        // A provider default the body cannot meet runs as off, and says so.
        let provider = plain_provider().with_acceptance(rule);
        let cp = provider.generate_checkpointed(&request(0.85), None, &mut |_| Ok(()), &mut || false).unwrap();
        assert_eq!(cp.acceptance, Acceptance::Off);
    }
    let off = GenerationRequest { acceptance: Some(Acceptance::Off), ..request(0.85) };
    let cp = plain_provider().generate_checkpointed(&off, None, &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!(cp.acceptance, Acceptance::Off);
}

#[test]
fn a_request_overrides_the_provider_default() {
    let r = request(0.0);
    let (drafted, whole) = right(&r);
    let off = GenerationRequest { acceptance: Some(Acceptance::Off), ..r.clone() };
    let cp = drafted.generate_checkpointed(&off, None, &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!((cp.acceptance, reads(&drafted)), (Acceptance::Off, 9), "no drafts read");
    assert_eq!(cp.token_ids, whole.token_ids);

    let drafted = drafted.with_acceptance(Acceptance::Off);
    assert_eq!(drafted.acceptance(), Acceptance::Off);
    let cp = drafted.generate_checkpointed(&r, None, &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!((cp.acceptance, reads(&drafted)), (Acceptance::Off, 9));
    let exact = GenerationRequest { acceptance: Some(Acceptance::Exact), ..r };
    let cp = drafted.generate_checkpointed(&exact, None, &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!((cp.acceptance, reads(&drafted)), (Acceptance::Exact, 2));
    assert_eq!((&cp.token_ids, &cp.text), (&whole.token_ids, &whole.text));
}

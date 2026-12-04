// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The Inkling body's rewind on the small model (inkling-body D42): a read of
//! one checked block, cut back to each length, reads on and drafts as a state
//! that never read the dropped tokens. Also the head's draft with a chooser.

use std::path::PathBuf;

use burn::tensor::{Device, Int, Tensor, TensorData};
use esp::infer::decoder::Body;
use esp::infer::inkling::{Checkpoint, DraftPlacement, InklingConfig, InklingModel, InklingSettings, InklingState};

/// The dropped tokens are read in a block of 8, the kept ones of the state
/// beside it in a block of `k`; the difference is that of the batch size.
const TOLERANCE: f32 = 1e-5;
const BLOCK: usize = 8;

fn model(draft: DraftPlacement, rewind_depth: Option<usize>) -> InklingModel {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling_tiny");
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    let checkpoint = Checkpoint::open(&directory, &config).unwrap();
    let settings = InklingSettings { draft, rewind_depth, ..InklingSettings::default() };
    InklingModel::load(checkpoint, &settings, &Device::flex()).unwrap()
}

/// The reference prompt then its greedy continuation, 52 tokens.
fn tokens() -> Vec<i64> {
    let json: serde_json::Value =
        serde_json::from_slice(include_bytes!("fixtures/inkling_tiny/reference.json")).unwrap();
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

/// Read `tokens` in one call; the scores of each.
fn read(model: &InklingModel, state: &mut InklingState, tokens: &[i64]) -> Vec<Vec<f32>> {
    let ids = Tensor::<1, Int>::from_data(TensorData::new(tokens.to_vec(), [tokens.len()]), &Device::flex());
    rows(model.scores(model.read_row(model.embed_row(ids), state).unwrap()))
}

/// Read `tokens` one call each.
fn read_singly(model: &InklingModel, state: &mut InklingState, tokens: &[i64]) -> Vec<Vec<f32>> {
    tokens.iter().flat_map(|&token| read(model, state, &[token])).collect()
}

#[derive(Default)]
struct Worst {
    scores: f32,
    draft_logits: f32,
    drafts_equal: usize,
}

/// For each `n`: read `n`, then a block of 8, cut back to `n + k`, then read
/// on singly; beside a state that read `n`, then `k`, then the same.
fn check(placement: DraftPlacement, starts: &[usize]) -> Worst {
    let (model, all) = (model(placement, None), tokens());
    assert!(model.rewind_depth() >= BLOCK);
    let mut worst = Worst::default();
    for &n in starts {
        let mut base = model.new_state();
        read(&model, &mut base, &all[..n]);
        let mut block = base.clone();
        read(&model, &mut block, &all[n..n + BLOCK]);
        for k in 1..=BLOCK {
            let mut rewound = block.clone();
            assert_eq!(model.rewind(&mut rewound, n + k), n + k);
            assert_eq!(model.position(&rewound), n + k);
            let mut never = base.clone();
            read(&model, &mut never, &all[n..n + k]);

            if placement != DraftPlacement::Off {
                let anchor = all[n + k] as u32;
                let (a, b) = (model.draft(&rewound, anchor).unwrap(), model.draft(&never, anchor).unwrap());
                assert_eq!(a.tokens, b.tokens, "n {n}, k {k}");
                worst.draft_logits = worst.draft_logits.max(apart(&rows(a.logits), &rows(b.logits)));
                worst.drafts_equal += 1;
            }

            let next = &all[n + k..(n + k + 4).min(all.len())];
            let (a, b) = (read_singly(&model, &mut rewound, next), read_singly(&model, &mut never, next));
            worst.scores = worst.scores.max(apart(&a, &b));
        }
    }
    println!(
        "{placement:?}: scores {:e}, draft logits {:e}, {} drafts equal",
        worst.scores, worst.draft_logits, worst.drafts_equal
    );
    worst
}

/// Starts before, across and past the main window (16) and the head's local
/// window (16), and past the end of the prompt (40).
const STARTS: [usize; 8] = [1, 5, 10, 12, 17, 20, 33, 40];

#[test]
fn a_cut_block_reads_on_as_if_never_read_with_drafting_off() {
    let worst = check(DraftPlacement::Off, &STARTS);
    assert!(worst.scores <= TOLERANCE, "{}", worst.scores);
}

#[test]
fn a_cut_block_reads_on_and_drafts_as_if_never_read_with_drafting_on() {
    let worst = check(DraftPlacement::Cpu, &STARTS);
    assert!(worst.scores <= TOLERANCE, "{}", worst.scores);
    assert!(worst.draft_logits <= TOLERANCE, "{}", worst.draft_logits);
    assert_eq!(worst.drafts_equal, STARTS.len() * BLOCK);
}

/// The cut itself adds no rounding: tokens read after the same history and
/// then dropped (a block, and single tokens across reads) leave a state that
/// reads on and drafts bit for bit as one that never read them.
#[test]
fn a_cut_is_bit_exact_against_the_same_history() {
    let (model, all) = (model(DraftPlacement::Cpu, None), tokens());
    for n in [5, 14, 30] {
        let mut kept = model.new_state();
        read(&model, &mut kept, &all[..n]);
        let mut cut = kept.clone();
        read(&model, &mut cut, &[7, 3, 11, 2, 9]);
        assert_eq!(model.rewind(&mut cut, n), n);
        let mut singly = kept.clone();
        read_singly(&model, &mut singly, &[4, 8, 1]);
        assert_eq!(model.rewind(&mut singly, n), n);
        let anchor = all[n] as u32;
        let expected = rows(model.draft(&kept, anchor).unwrap().logits);
        let next = &all[n..n + 6];
        let reads = read_singly(&model, &mut kept, next);
        for mut state in [cut, singly] {
            assert_eq!(rows(model.draft(&state, anchor).unwrap().logits), expected, "n {n}");
            assert_eq!(read_singly(&model, &mut state, next), reads, "n {n}");
        }
    }
}

/// Dropping positions that came from an earlier read than the newest one.
#[test]
fn a_rewind_reaches_across_reads_within_its_depth() {
    let (model, all) = (model(DraftPlacement::Cpu, None), tokens());
    let mut state = model.new_state();
    read(&model, &mut state, &all[..30]);
    read_singly(&model, &mut state, &all[30..34]);
    assert_eq!(model.rewind(&mut state, 27), 27);
    let mut never = model.new_state();
    read(&model, &mut never, &all[..27]);
    let anchor = all[27] as u32;
    let (a, b) = (model.draft(&state, anchor).unwrap(), model.draft(&never, anchor).unwrap());
    assert_eq!(a.tokens, b.tokens);
    let drafts = apart(&rows(a.logits), &rows(b.logits));
    let scores = apart(&read_singly(&model, &mut state, &all[27..35]), &read_singly(&model, &mut never, &all[27..35]));
    println!("across reads: scores {scores:e}, draft logits {drafts:e}");
    assert!(scores <= TOLERANCE && drafts <= TOLERANCE, "{scores} {drafts}");
}

/// Past the depth a rewind starts over and says so; reading on from there is
/// a fresh read. A rewind to or past the end stays.
#[test]
fn a_rewind_past_its_depth_starts_over() {
    let all = tokens();
    for depth in [None, Some(2)] {
        let model = model(DraftPlacement::Cpu, depth);
        let reach = model.rewind_depth();
        let mut state = model.new_state();
        read(&model, &mut state, &all[..40]);
        read(&model, &mut state, &all[40..48]);
        assert_eq!(model.rewind(&mut state, 60), 48);
        assert_eq!(model.rewind(&mut state, 48), 48);
        assert_eq!(model.rewind(&mut state, 48 - reach - 1), 0, "depth {reach}");
        assert_eq!(model.position(&state), 0);
        let ours = read(&model, &mut state, &all[..20]);
        let mut fresh = model.new_state();
        assert_eq!(ours, read(&model, &mut fresh, &all[..20]));
        let anchor = all[20] as u32;
        assert_eq!(rows(model.draft(&state, anchor).unwrap().logits), rows(model.draft(&fresh, anchor).unwrap().logits));
    }
}

#[test]
fn a_rewind_to_zero_is_a_fresh_state() {
    let (model, all) = (model(DraftPlacement::Cpu, None), tokens());
    let mut state = model.new_state();
    read(&model, &mut state, &all[..3]);
    assert_eq!(model.rewind(&mut state, 0), 0);
    assert!(model.draft(&state, 1).is_err(), "nothing is read");
}

#[test]
fn an_argmax_chooser_drafts_what_draft_does() {
    let (model, all) = (model(DraftPlacement::Cpu, None), tokens());
    for n in [1, 20, 39] {
        let mut state = model.new_state();
        read(&model, &mut state, &all[..n]);
        let anchor = all[n] as u32;
        let draft = model.draft(&state, anchor).unwrap();
        let mut seen = Vec::new();
        let chosen = model
            .draft_with(&state, anchor, &mut |row| {
                seen.push(row.to_vec());
                let mut best = 0;
                for (index, score) in row.iter().enumerate() {
                    if *score > row[best] {
                        best = index;
                    }
                }
                best as u32
            })
            .unwrap();
        assert_eq!(chosen, draft.tokens);
        assert_eq!(seen, rows(draft.logits), "the chooser sees the draft's final logits");
        assert!(seen.iter().all(|row| row.len() == model.vocab_size()));
    }
}

/// Scores at a step depend on the tokens chosen before it, and on nothing
/// else: two chains that agree on their first three choices see the same
/// first four rows, and the second row already differs from the greedy one.
#[test]
fn the_chain_follows_the_chosen_tokens() {
    let (model, all) = (model(DraftPlacement::Cpu, None), tokens());
    let mut state = model.new_state();
    read(&model, &mut state, &all[..20]);
    let anchor = all[20] as u32;
    let greedy = model.draft(&state, anchor).unwrap();
    let vocab = model.vocab_size() as u32;
    let fixed: Vec<u32> = greedy.tokens.iter().map(|token| (token + 1) % vocab).collect();

    let run = |choice: &dyn Fn(usize, &[f32]) -> u32| {
        let (mut seen, mut step) = (Vec::new(), 0);
        let tokens = model
            .draft_with(&state, anchor, &mut |row| {
                seen.push(row.to_vec());
                step += 1;
                choice(step - 1, row)
            })
            .unwrap();
        (tokens, seen)
    };
    let (tokens, all_fixed) = run(&|step, _| fixed[step]);
    assert_eq!(tokens, fixed);
    let greedy_rows = rows(greedy.logits);
    assert_eq!(all_fixed[0], greedy_rows[0], "the first step reads only the anchor");
    assert_ne!(all_fixed[1], greedy_rows[1], "the second step reads the first choice");

    let (tokens, prefix) = run(&|step, row| {
        if step < 3 {
            fixed[step]
        } else {
            row.iter().enumerate().fold(0, |best, (index, score)| if *score > row[best] { index } else { best }) as u32
        }
    });
    assert_eq!(&tokens[..3], &fixed[..3]);
    assert_eq!(&prefix[..4], &all_fixed[..4]);

    let refused = model.draft_with(&state, anchor, &mut |_| vocab);
    assert!(refused.is_err(), "a chosen id outside the vocabulary is refused");
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The published prediction head beside the separate PyTorch transcription
//! of vLLM's drafter (inkling-body P5, D38): `inkling2_mini_draft.json` holds,
//! for four prompts, the four main-model states of the last prompt token at
//! sampled columns, then for a draft from the anchor the tokens, the top five
//! and sampled columns of the base and final scores at each of the 7
//! positions, and each position's choice margin.
//!
//! `ESP_INKLING_DIR=/path/to/Inkling-2-Mini cargo test --release -p esp --features inkling,decoder-flex --test inkling_draft_scores -- --ignored --nocapture`
//!
//! `ESP_INKLING_DEVICE` is cpu (default) or gpu (feature `decoder-wgpu`, the
//! GPU settings with `ESP_INKLING_EXPERT_CACHE_GB` of experts, 3 by default);
//! `ESP_INKLING_DRAFT` places the head, cpu (default) or body.

use std::path::PathBuf;
use std::time::Instant;

#[cfg(feature = "decoder-wgpu")]
use burn::tensor::{Device, Int, Tensor, TensorData};
use esp::infer::decoder::Body;
use esp::infer::inkling::{Checkpoint, DraftPlacement, InklingConfig, InklingModel, InklingSettings};
use serde::Deserialize;

#[derive(Deserialize)]
struct Row {
    top_ids: Vec<usize>,
    top_scores: Vec<f32>,
    sampled: Vec<f32>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<i64>,
    anchor: u32,
    anchor_margin: f32,
    drafts: Vec<u32>,
    main_continuation: Vec<u32>,
    base_logits: Vec<Row>,
    logits: Vec<Row>,
    choice_margins: Vec<f32>,
    state_columns: Vec<usize>,
    last_read_features: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct Reference {
    vocab: usize,
    sampled_columns: Vec<usize>,
    cases: Vec<Case>,
}

/// How far `ours` is from the reference's row at the columns it recorded.
fn apart(ours: &[f32], theirs: &Row, sampled: &[usize]) -> f32 {
    let top = theirs.top_ids.iter().zip(&theirs.top_scores);
    let fixed = sampled.iter().zip(&theirs.sampled);
    top.chain(fixed).map(|(&column, score)| (ours[column] - score).abs()).fold(0.0, f32::max)
}

/// Ids of the five highest scores, highest first.
fn top_five(row: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    order.truncate(5);
    order
}

fn best(row: &[f32]) -> u32 {
    top_five(row)[0] as u32
}

fn short(values: &[f32]) -> String {
    values.iter().map(|value| format!("{value:.1e}")).collect::<Vec<_>>().join(" ")
}

fn rows(t: Tensor<2>) -> Vec<Vec<f32>> {
    let width = t.dims()[1];
    t.into_data().try_to_vec::<f32>().unwrap().chunks(width).map(<[f32]>::to_vec).collect()
}

#[cfg(feature = "decoder-wgpu")]
fn gpu_device() -> Device {
    Device::wgpu(esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0)
}

#[cfg(not(feature = "decoder-wgpu"))]
fn gpu_device() -> Device {
    panic!("ESP_INKLING_DEVICE=gpu needs feature decoder-wgpu")
}

#[test]
#[ignore = "needs ESP_INKLING_DIR with mtp.safetensors, 16 GB of memory and several minutes"]
fn the_published_head_drafts_as_the_transcription_drafts() {
    let directory = PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR must be set"));
    let reference: Reference = serde_json::from_slice(include_bytes!("fixtures/inkling2_mini_draft.json")).unwrap();
    let gpu = match std::env::var("ESP_INKLING_DEVICE").as_deref() {
        Ok("gpu") => true,
        Ok("cpu") | Err(_) => false,
        Ok(other) => panic!("ESP_INKLING_DEVICE is cpu or gpu, not {other}"),
    };
    let draft = match std::env::var("ESP_INKLING_DRAFT").as_deref() {
        Ok("cpu") | Err(_) => DraftPlacement::Cpu,
        Ok("body") => DraftPlacement::Body,
        Ok(other) => panic!("ESP_INKLING_DRAFT is cpu or body, not {other}"),
    };
    let gigabytes: usize = std::env::var("ESP_INKLING_EXPERT_CACHE_GB")
        .map_or(if gpu { 3 } else { 8 }, |value| value.parse().expect("a whole number"));
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    let checkpoint = Checkpoint::open(&directory, &config).unwrap();
    let device = if gpu { gpu_device() } else { Device::flex() };
    let settings = if gpu {
        InklingSettings { draft, ..InklingSettings::gpu(gigabytes << 30, 0) }
    } else {
        InklingSettings { expert_cache_bytes: gigabytes << 30, draft, ..InklingSettings::default() }
    };
    println!("device {}, {gigabytes} GiB of experts, {settings:?}", if gpu { "gpu" } else { "cpu" });
    let started = Instant::now();
    let model = InklingModel::load(checkpoint, &settings, &device).unwrap();
    let opened = model.head_opened().expect("the head is placed");
    println!(
        "loaded in {:.1} s; the head took {:.1} s of it ({:.1} s folding hidden_out into {} output rows) and holds {:.1} MiB",
        started.elapsed().as_secs_f64(),
        opened.seconds,
        opened.fold_seconds,
        model.vocab_size(),
        opened.bytes as f64 / (1 << 20) as f64,
    );
    assert_eq!(model.vocab_size(), reference.vocab);

    let mut divergences = Vec::new();
    let (mut worst_states, mut worst_base, mut worst_logits) = (0f32, 0f32, 0f32);
    for case in &reference.cases {
        let started = Instant::now();
        let mut state = model.new_state();
        let ids = Tensor::<1, Int>::from_data(TensorData::new(case.ids.clone(), [case.ids.len()]), &device);
        let (hidden, features) = model.read_row_features(model.embed_row(ids), &mut state).unwrap();
        let tokens = case.ids.len();
        let width = config.text_config.hidden_size;
        let last = model.scores(hidden.slice([tokens - 1..tokens, 0..width])).into_data().try_to_vec::<f32>().unwrap();
        let features = features.expect("the head is placed").into_data().try_to_vec::<f32>().unwrap();
        let taps = case.last_read_features.len();
        let newest = &features[(tokens - 1) * taps * width..];
        let states = (0..taps)
            .flat_map(|tap| case.state_columns.iter().zip(&case.last_read_features[tap]).map(move |(&column, &value)| (tap, column, value)))
            .map(|(tap, column, value)| (newest[tap * width + column] - value).abs())
            .fold(0f32, f32::max);
        let read_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        let draft = model.draft(&state, case.anchor).unwrap();
        let draft_seconds = started.elapsed().as_secs_f64();
        let (base, logits) = (rows(draft.base_logits), rows(draft.logits));
        let at = |rows: &[Vec<f32>], theirs: &[Row], j: usize| apart(&rows[j], &theirs[j], &reference.sampled_columns);
        let base_apart: Vec<f32> = (0..7).map(|j| at(&base, &case.base_logits, j)).collect();
        let logits_apart: Vec<f32> = (0..7).map(|j| at(&logits, &case.logits, j)).collect();
        // A later position reads the chosen token, so after a differing
        // choice its scores are not comparable; the first difference is
        // allowed only where the margin does not cover twice the measured
        // difference of the two top scores.
        let first_different = draft.tokens.iter().zip(&case.drafts).position(|(a, b)| a != b);
        let compared = first_different.map_or(7, |j| j + 1);
        let largest = |values: &[f32]| values[..compared].iter().copied().fold(0f32, f32::max);
        let tops: Vec<bool> = (0..compared).map(|j| top_five(&logits[j]) == case.logits[j].top_ids).collect();
        println!("{:?}", case.text);
        println!(
            "  read {tokens} tokens in {read_seconds:.1} s; anchor {} (ours {}, reference margin {:.2e}); draft {draft_seconds:.2} s",
            case.anchor,
            best(&last),
            case.anchor_margin
        );
        println!(
            "  largest apart: captured states {states:.2e}, base logits {:.2e}, final logits {:.2e} (over {compared} positions); \
             smallest reference choice margin {:.2e}",
            largest(&base_apart),
            largest(&logits_apart),
            case.choice_margins[..compared].iter().copied().fold(f32::INFINITY, f32::min)
        );
        println!(
            "  per position: base {}\n                final {}\n                margin {}",
            short(&base_apart),
            short(&logits_apart),
            short(&case.choice_margins)
        );
        println!("  drafts ours {:?}\n         ref  {:?}\n  main model's continuation {:?}; top five equal {tops:?}", draft.tokens, case.drafts, case.main_continuation);
        let agree = draft.tokens.iter().zip(&case.main_continuation).take_while(|(a, b)| a == b).count();
        println!("  leading drafts equal to the main model's continuation: {agree} of 7");
        if let Some(j) = first_different {
            println!(
                "  DIFFERS at position {j}: ours {}, reference {}, margin {:.2e} against final logits {:.2e} apart",
                draft.tokens[j], case.drafts[j], case.choice_margins[j], logits_apart[j]
            );
            divergences.push((case.text.clone(), j, case.choice_margins[j], logits_apart[j]));
        }
        worst_states = worst_states.max(states);
        worst_base = worst_base.max(largest(&base_apart));
        worst_logits = worst_logits.max(largest(&logits_apart));
        assert!(
            first_different.is_none_or(|j| case.choice_margins[j] <= 2.0 * logits_apart[j]),
            "{:?}: a draft differs at a position whose margin covers the difference",
            case.text
        );
    }
    println!("largest over the cases: captured states {worst_states:.2e}, base logits {worst_base:.2e}, final logits {worst_logits:.2e}");
    println!("drafts that differ (case, position, reference margin, final logits apart there): {divergences:?}");
}

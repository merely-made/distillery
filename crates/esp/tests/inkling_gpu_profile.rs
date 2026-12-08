// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Where a token's time goes on the laptop GPU (inkling-body F18's open
//! question). Reads the body's `probe` counters; measures nothing else about
//! correctness.
//!
//! `ESP_INKLING_DIR=/path/to/Inkling-2-Mini ESP_INKLING_PROFILE_SYNC=1 cargo test --release -p esp --features inkling,decoder-flex,decoder-wgpu --test inkling_gpu_profile -- --ignored --nocapture`
//!
//! `ESP_INKLING_PROFILE_SYNC` is 1 (sync the device at every span edge, so
//! each category's time is real) or 0 (no extra syncs: the total only).
//! `ESP_INKLING_PROFILE_TOKENS` is how many tokens to decode (20 by default),
//! `ESP_INKLING_EXPERT_CACHE_GB` the device expert budget (3),
//! `ESP_INKLING_HOST_CACHE_GB` the host tier of built experts (0, off).

use std::path::PathBuf;
use std::time::Instant;

use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use esp::infer::decoder::Body;
use esp::infer::inkling::{Checkpoint, InklingConfig, InklingModel, InklingSettings, probe};
use serde::Deserialize;

/// Tokens before the average starts: the cache and kernels are still warming.
const SKIP: usize = 3;

#[derive(Deserialize)]
struct Case {
    ids: Vec<i64>,
}

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

fn env_number(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |value| value.parse().expect("a whole number"))
}

/// Seconds in the category `name` of a probe table.
fn seconds_in(table: &[(&str, u64, f64)], name: &str) -> f64 {
    table.iter().find(|row| row.0 == name).map_or(0.0, |row| row.2)
}

fn best(row: &[f32]) -> i64 {
    let mut best = 0;
    for (index, score) in row.iter().enumerate() {
        if *score > row[best] {
            best = index;
        }
    }
    best as i64
}

#[test]
#[ignore = "needs ESP_INKLING_DIR, the laptop GPU and several minutes"]
fn where_a_gpu_token_goes() {
    let directory = PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR must be set"));
    let sync = env_number("ESP_INKLING_PROFILE_SYNC", 1) == 1;
    let tokens = env_number("ESP_INKLING_PROFILE_TOKENS", 20);
    let gigabytes = env_number("ESP_INKLING_EXPERT_CACHE_GB", 3);
    let host_gigabytes = env_number("ESP_INKLING_HOST_CACHE_GB", 0);
    let reference: Reference = serde_json::from_slice(include_bytes!("inkling2_mini_scores.json")).unwrap();
    let ids = reference.cases[0].ids.clone();

    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    let checkpoint = Checkpoint::open(&directory, &config).unwrap();
    let device = Device::wgpu(esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0);
    let model = InklingModel::load(checkpoint, &InklingSettings::gpu(gigabytes << 30, host_gigabytes << 30), &device).unwrap();
    println!("sync per span: {sync}, {tokens} tokens, {gigabytes} GiB of experts on the device, {host_gigabytes} GiB on the host");

    // The prompt, with the counters on so its misses count toward the distinct set.
    probe::enable(&device, sync);
    let started = Instant::now();
    let mut state = model.new_state();
    let prompt = Tensor::<1, Int>::from_data(TensorData::new(ids.clone(), [ids.len()]), &device);
    let hidden = model.read_row(model.embed_row(prompt), &mut state).unwrap();
    let rows = model.scores(hidden).into_data().try_to_vec::<f32>().unwrap();
    let mut last = rows[rows.len() - model.vocab_size()..].to_vec();
    println!("prompt of {} tokens: {:.1} s, {} distinct experts", ids.len(), started.elapsed().as_secs_f64(), probe::distinct_experts());

    let mut sums: Vec<(&str, u64, f64)> = Vec::new();
    let (mut wall, mut counted, mut hit_sum, mut miss_sum, mut widened) = (0.0, 0usize, 0u64, 0u64, 0u64);
    let mut tier_sum = (0u64, 0u64, 0u64);
    for step in 0..tokens {
        let input = Tensor::<2, Int>::from_data(TensorData::new(vec![best(&last)], [1, 1]), &device);
        probe::reset();
        device.sync().unwrap();
        let started = Instant::now();
        last = model.read(input, &mut state).unwrap().into_data().try_to_vec::<f32>().unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let (hits, misses) = probe::hits_and_misses();
        let (device_hits, host_hits, file_misses) = probe::tiers();
        let table = probe::snapshot();
        let accounted: f64 = table.iter().map(|row| row.2).sum();
        println!(
            "token {step}: {seconds:.2} s, accounted {accounted:.2} s, device hits {device_hits}, host hits {host_hits}, file misses {file_misses},              read {:.2} s, build {:.2} s, upload {:.2} s, distinct so far {}",
            seconds_in(&table, "miss_read"),
            seconds_in(&table, "miss_build"),
            seconds_in(&table, "miss_upload"),
            probe::distinct_experts()
        );
        if step < SKIP {
            continue;
        }
        wall += seconds;
        counted += 1;
        hit_sum += hits;
        miss_sum += misses;
        tier_sum = (tier_sum.0 + device_hits, tier_sum.1 + host_hits, tier_sum.2 + file_misses);
        widened += probe::widened_values();
        if sums.is_empty() {
            sums = table;
        } else {
            for (sum, row) in sums.iter_mut().zip(&table) {
                sum.1 += row.1;
                sum.2 += row.2;
            }
        }
    }
    probe::disable();

    let n = counted as f64;
    println!("\nsteady state, mean of {counted} tokens after {SKIP}: {:.2} s a token", wall / n);
    let accounted: f64 = sums.iter().map(|row| row.2).sum::<f64>() / n;
    for (name, count, seconds) in &sums {
        println!("  {name:12} {:8.3} s  {:5.1}%  {:7.1} calls", seconds / n, 100.0 * seconds / n / (wall / n), *count as f64 / n);
    }
    println!("  accounted {accounted:.3} s ({:.1}%)", 100.0 * accounted / (wall / n));
    println!(
        "  expert uses {:.0} a token, hits {:.1}, misses {:.1}, hit rate {:.3}; widened {:.1} M values a token",
        (hit_sum + miss_sum) as f64 / n,
        hit_sum as f64 / n,
        miss_sum as f64 / n,
        hit_sum as f64 / (hit_sum + miss_sum).max(1) as f64,
        widened as f64 / n / 1e6,
    );
    println!(
        "  by tier a token: device hits {:.1}, host hits {:.1}, file misses {:.1}",
        tier_sum.0 as f64 / n,
        tier_sum.1 as f64 / n,
        tier_sum.2 as f64 / n,
    );
    let per = |name: &str, count: f64| {
        let total = sums.iter().find(|row| row.0 == name).map_or(0.0, |row| row.2) / n;
        println!("  {name}: {:.3} s a token, {:.1} ms each", total, 1e3 * total / count.max(1.0));
    };
    per("miss_read", tier_sum.2 as f64 / n);
    per("miss_build", tier_sum.2 as f64 / n);
    per("miss_upload", (tier_sum.1 + tier_sum.2) as f64 / n);
    println!("  distinct (layer, expert) pairs touched, prompt and tokens: {}", probe::distinct_experts());
}

/// A row times a matrix plus its sum, held as f32, and times one held as half floats and
/// cast at the multiply, at the sizes the body uses; each read back. The
/// difference is the cast's cost in use.
#[test]
#[ignore = "needs the laptop GPU"]
fn a_widen_in_isolation() {
    let device = Device::wgpu(esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0);
    for (rows, columns) in [(2304usize, 3072usize), (2304, 1152), (3072, 2304), (2304, 32_768)] {
        let make = |dtype: DType, size: usize| {
            let data = TensorData::try_from_bytes_vec((0..rows * columns).flat_map(|_| if size == 4 { [0u8, 0, 0x80, 0x3f] } else { [0u8, 0x3c, 0, 0] }.into_iter().take(size)).collect::<Vec<u8>>(), [rows, columns], dtype).unwrap();
            Tensor::<2>::from_data(data, (&device, dtype))
        };
        let (held_f32, held_f16) = (make(DType::F32, 4), make(DType::F16, 2));
        let row = Tensor::<2>::ones([1, rows], &device);
        device.sync().unwrap();
        let time = |widen: bool| {
            let rounds = 30;
            let run = || {
                let weight = if widen { held_f16.clone().cast(DType::F32) } else { held_f32.clone() };
                let _ = (row.clone().matmul(weight.clone()).sum() + weight.sum()).into_data();
            };
            run();
            let started = Instant::now();
            for _ in 0..rounds {
                run();
            }
            started.elapsed().as_secs_f64() / rounds as f64
        };
        let (plain, widened) = (time(false), time(true));
        println!(
            "[{rows}, {columns}] ({:.1} M values): f32 held {:.3} ms, half held and cast {:.3} ms, cast costs {:.3} ms",
            (rows * columns) as f64 / 1e6,
            plain * 1e3,
            widened * 1e3,
            (widened - plain) * 1e3,
        );
    }
}

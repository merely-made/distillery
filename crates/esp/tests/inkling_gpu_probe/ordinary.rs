// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Half-float ordinary weights: one real projection three ways, and the
//! largest tensor (the output embedding) as F16.

use std::time::Instant;

use burn::tensor::{DType, Device, Tensor, TensorData};
use esp::infer::inkling::Checkpoint;

use super::{Rng, attempt, dot, ms, read, rel_rms, unit_rows};

const REPEATS: usize = 100;
const WARMUP: usize = 5;
const PROJECTION: &str = "model.llm.layers.0.attn.wq_du.weight";
const UNEMBED: &str = "model.llm.unembed.weight";

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect()
}

/// `[out, in]` on the device as `[in, out]`, held as f32 or F16.
fn on_device(host: &[f32], out: usize, inn: usize, dtype: DType, device: &Device) -> Tensor<2> {
    let data = match dtype {
        DType::F16 => TensorData::try_from_bytes_vec(f16_bytes(host), [out, inn], DType::F16).unwrap(),
        _ => TensorData::new(host.to_vec(), [out, inn]),
    };
    let t = Tensor::<2>::from_data(data, (device, dtype)).swap_dims(0, 1);
    device.sync().expect("sync");
    t
}

/// `x [rows, in]` times `W^T` on the CPU, `W` being `[out, in]`.
fn cpu_product(x: &[f32], w: &[f32], rows: usize, out: usize, inn: usize) -> Vec<f32> {
    (0..rows).flat_map(|r| (0..out).map(move |o| (r, o))).map(|(r, o)| dot(&x[r * inn..(r + 1) * inn], &w[o * inn..(o + 1) * inn])).collect()
}

/// Mean seconds of `run` after warm-up, each run read back.
fn timed(run: impl Fn() -> Vec<f32>) -> f64 {
    for _ in 0..WARMUP {
        assert!(run().iter().all(|v| v.is_finite()));
    }
    let started = Instant::now();
    for _ in 0..REPEATS {
        run();
    }
    started.elapsed().as_secs_f64() / REPEATS as f64
}

pub fn run(checkpoint: &mut Checkpoint, device: &Device, hidden: usize) {
    let shape = checkpoint.shape(PROJECTION).unwrap();
    let (out, inn) = (shape[0], shape[1]);
    let w = checkpoint.read_f32(PROJECTION, usize::MAX).unwrap();
    let mut rng = Rng(0x0DDB_1A5E_5BAD_5EED);
    let x = unit_rows(&mut rng, 32, inn);
    println!("\nC. half-float ordinary weights: {PROJECTION} [{out}, {inn}], then the output embedding");
    println!("{:<34} {:>10} {:>12} {:>12} {:>12} {:>12}", "route", "MB held", "err 1 row", "err 32 rows", "1 row ms", "32 rows ms");
    let want = [cpu_product(&x[..inn], &w, 1, out, inn), cpu_product(&x, &w, 32, out, inn)];
    for route in ["(i) f32 weight, f32 activations", "(ii) F16 weight, F16 activations", "(iii) F16 weight cast to f32 at use"] {
        let result = attempt(|| {
            let f16 = !route.starts_with("(i)");
            let weight = on_device(&w, out, inn, if f16 { DType::F16 } else { DType::F32 }, device);
            let bytes = out * inn * if f16 { 2 } else { 4 };
            let mut cells = [f64::NAN; 4];
            for (slot, rows) in [1usize, 32].into_iter().enumerate() {
                let xs = Tensor::<2>::from_data(TensorData::new(x[..rows * inn].to_vec(), [rows, inn]), device);
                let xs = if route.starts_with("(ii)") { xs.cast(DType::F16) } else { xs };
                let run = || {
                    let product = if route.starts_with("(iii)") {
                        xs.clone().matmul(weight.clone().cast(DType::F32))
                    } else {
                        xs.clone().matmul(weight.clone())
                    };
                    read(product.cast(DType::F32))
                };
                cells[slot] = rel_rms(&run(), &want[slot]);
                cells[2 + slot] = timed(run);
            }
            (bytes, cells)
        });
        match result {
            Ok((bytes, c)) => {
                assert!(c.iter().all(|v| v.is_finite()));
                println!("{route:<34} {:>10.2} {:>12.2e} {:>12.2e} {:>12.3} {:>12.3}", bytes as f64 / 1e6, c[0], c[1], ms(c[2]), ms(c[3]));
            },
            Err(m) => println!("{route:<34} refused: {m}"),
        }
    }
    println!("err = relative RMS against f32 weights and activations on the CPU; time = mean of {REPEATS} after {WARMUP} warm-up, read back");
    unembed(checkpoint, device, hidden);
}

/// The output embedding's unpadded rows as one F16 tensor, then one 1-row product.
fn unembed(checkpoint: &mut Checkpoint, device: &Device, hidden: usize) {
    let rows = 200_058usize;
    let shape = checkpoint.shape(UNEMBED).unwrap();
    println!("\n{UNEMBED} stored shape {shape:?}; first {rows} rows as F16 ({:.3} GB)", (rows * hidden * 2) as f64 / 1e9);
    let started = Instant::now();
    let mut bytes: Vec<u8> = Vec::with_capacity(rows * hidden * 2);
    let mut head: Vec<f32> = Vec::new();
    let mut first = 0;
    while first < rows {
        let count = (rows - first).min(20_000);
        let part = checkpoint.read_rows_f32(UNEMBED, first, count).unwrap();
        if first == 0 {
            head = part[..4096 * hidden].to_vec();
        }
        bytes.extend(f16_bytes(&part));
        first += count;
    }
    let host_s = started.elapsed().as_secs_f64();
    let mut rng = Rng(0xFEED_FACE_CAFE_BEEF);
    let x = unit_rows(&mut rng, 1, hidden);
    let result = attempt(|| {
        let started = Instant::now();
        let data = TensorData::try_from_bytes_vec(bytes, [rows, hidden], DType::F16).unwrap();
        let weight = Tensor::<2>::from_data(data, (device, DType::F16)).swap_dims(0, 1);
        device.sync().expect("sync");
        let upload = started.elapsed().as_secs_f64();
        let xs = Tensor::<2>::from_data(TensorData::new(x.clone(), [1, hidden]), device).cast(DType::F16);
        let started = Instant::now();
        let got = read(xs.clone().matmul(weight.clone()).cast(DType::F32));
        let first_product = started.elapsed().as_secs_f64();
        let again = timed(|| read(xs.clone().matmul(weight.clone()).cast(DType::F32)));
        (upload, first_product, again, got)
    });
    match result {
        Ok((upload, first_product, again, got)) => {
            let rounded: Vec<f32> = head.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
            let want = cpu_product(&x, &rounded, 1, 4096, hidden);
            let err = rel_rms(&got[..4096], &want);
            assert!(got.iter().all(|v| v.is_finite()) && err.is_finite());
            println!("read+convert on the host {:.2} s; upload {:.3} s; first 1-row multiply {:.1} ms; steady {:.3} ms ({REPEATS} reps)", host_s, upload, ms(first_product), ms(again));
            println!("1-row output {} wide, first 4096 columns against f32 on the CPU (F16-rounded weights): relative RMS {err:.2e}", got.len());
        },
        Err(m) => println!("upload or multiply refused: {m}"),
    }
}

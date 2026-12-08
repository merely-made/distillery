// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What the Inkling 2 Mini text decoder would ask of the laptop GPU. Two
//! measurements on the discrete GPU: experts held as the checkpoint stores them
//! (Burn `PackedU32`) with f32 and F16 activations, and ordinary weights held as
//! F16. It measures error and time; it decides nothing.
//!
//! `ESP_INKLING_DIR=/path/to/Inkling-2-Mini cargo test --release -p esp --features inkling,decoder-flex,decoder-wgpu --test inkling_gpu_probe -- --ignored --nocapture`

use std::path::PathBuf;
use std::time::Instant;

use burn::tensor::activation::sigmoid;
use burn::tensor::quantization::{QuantScheme, QuantStore, QuantValue, ScaleDtype};
use burn::tensor::{DType, Device, Tensor, TensorData};
use esp::infer::inkling::checkpoint::StoredMatrix;
use esp::infer::inkling::quant::e4m3;
use esp::infer::inkling::{Checkpoint, Expert, InklingConfig};

#[path = "inkling_gpu_probe/ordinary.rs"]
mod ordinary;

pub struct Rng(pub u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn gaussian(&mut self) -> f32 {
        let (a, b) = (self.next(), self.next());
        ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    }
}

/// `rows` of width `width`, each scaled to unit root mean square.
pub fn unit_rows(rng: &mut Rng, rows: usize, width: usize) -> Vec<f32> {
    let mut out: Vec<f32> = (0..rows * width).map(|_| rng.gaussian()).collect();
    for row in out.chunks_mut(width) {
        let rms = (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / width as f64).sqrt() as f32;
        row.iter_mut().for_each(|v| *v /= rms);
    }
    out
}

pub fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let diff: f64 = got.iter().zip(want).map(|(g, w)| f64::from(g - w).powi(2)).sum();
    let norm: f64 = want.iter().map(|w| f64::from(*w).powi(2)).sum();
    (diff / norm).sqrt()
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn ms(seconds: f64) -> f64 {
    seconds * 1e3
}

pub fn read(t: Tensor<2>) -> Vec<f32> {
    t.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

/// Run `f`; a panic comes back as its message.
pub fn attempt<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|p| {
        let m = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
        format!("panicked: {}", m.unwrap_or_else(|| "(no message)".into()).replace('\n', " | "))
    })
}

fn nvfp4() -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::E2M1)
        .with_store(QuantStore::PackedU32(0))
        .per_block([16], ScaleDtype::UE4M3)
        .per_tensor(ScaleDtype::F32)
}

fn mxfp8() -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::E4M3)
        .with_store(QuantStore::PackedU32(0))
        .per_block([32], ScaleDtype::UE8M0)
}

/// Regroup rows stored alternating (gate, up, gate, up, ...) into every gate
/// row, then every up row. `bytes` holds `rows` rows of `row_bytes` each.
fn regroup(bytes: &[u8], rows: usize, row_bytes: usize) -> Vec<u8> {
    let half = rows / 2;
    let mut out = vec![0u8; bytes.len()];
    for (row, values) in bytes.chunks_exact(row_bytes).enumerate() {
        let target = (row % 2) * half + row / 2;
        out[target * row_bytes..][..row_bytes].copy_from_slice(values);
    }
    out
}

/// Seconds spent on each step of building one matrix.
#[derive(Default, Clone, Copy)]
struct Steps {
    regroup: f64,
    build: f64,
    upload: f64,
}

impl Steps {
    fn add(&mut self, o: Steps) {
        self.regroup += o.regroup;
        self.build += o.build;
        self.upload += o.upload;
    }
}

/// Burn tensor data from the checkpoint's codes and scales; `regrouped` puts
/// gate rows before up rows on the host first (codes and scales alike).
fn data_of(s: &StoredMatrix, rows: usize, cols: usize, nv: bool, regrouped: bool) -> (TensorData, Steps) {
    let started = Instant::now();
    let (code_row, scale_row) = if nv { (cols / 2, cols / 16) } else { (cols, cols / 32) };
    let (codes, scales) = if regrouped {
        (regroup(&s.codes, rows, code_row), regroup(&s.scales, rows, scale_row))
    } else {
        (s.codes.clone(), s.scales.clone())
    };
    let regroup_s = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let (values, scales, scheme, global): (Vec<i8>, Vec<f32>, QuantScheme, Option<f32>) = if nv {
        let v = codes.iter().flat_map(|b| [(b & 0xF) as i8, (b >> 4) as i8]).collect();
        (v, scales.iter().map(|&b| e4m3(b)).collect(), nvfp4(), s.factor)
    } else {
        let v = codes.iter().map(|&b| b as i8).collect();
        let p2 = |b: u8| f32::from_bits(if b == 0 { 1 << 22 } else { u32::from(b) << 23 });
        (v, scales.iter().map(|&b| p2(b)).collect(), mxfp8(), None)
    };
    let data = TensorData::quantized::<i8, _>(values, [rows, cols], scheme, &scales, global);
    let build = started.elapsed().as_secs_f64();
    (data, Steps { regroup: regroup_s, build, upload: 0.0 })
}

/// The matrix on the device as `[in, out]`, with the seconds it took.
fn upload(data: TensorData, device: &Device) -> (Tensor<2>, f64) {
    let started = Instant::now();
    let dtype = data.dtype();
    let on = Tensor::<2>::from_data(data, (device, dtype)).transpose();
    device.sync().expect("sync");
    (on, started.elapsed().as_secs_f64())
}

struct Held {
    gate_up: Tensor<2>,
    down: Tensor<2>,
}

struct Facts {
    read: f64,
    steps: Steps,
    bytes: usize,
}

/// One whole expert on the device from the stored bytes; also returns the
/// host-side data for checking.
fn build(checkpoint: &mut Checkpoint, layer: usize, index: usize, nv: bool, hidden: usize, inter: usize, device: &Device) -> (Held, Facts) {
    let started = Instant::now();
    let w13 = checkpoint.stored_matrix(layer, index, "w13_weight").unwrap();
    let w2 = checkpoint.stored_matrix(layer, index, "w2_weight").unwrap();
    let read_s = started.elapsed().as_secs_f64();
    let (a, mut steps) = data_of(&w13, 2 * inter, hidden, nv, true);
    let (b, more) = data_of(&w2, hidden, inter, nv, false);
    steps.add(more);
    let bytes = a.as_bytes().len() + b.as_bytes().len();
    let (gate_up, ua) = upload(a, device);
    let (down, ub) = upload(b, device);
    steps.upload = ua + ub;
    (Held { gate_up, down }, Facts { read: read_s, steps, bytes })
}

fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

/// The expert on the CPU in f32 (`experts_of` in the model, one expert).
fn cpu_expert(x: &[f32], e: &Expert, hidden: usize, inter: usize, caps: (f32, f32)) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    let mut inner = vec![0.0; inter];
    for (xr, or) in x.chunks(hidden).zip(out.chunks_mut(hidden)) {
        for (j, slot) in inner.iter_mut().enumerate() {
            let gate = dot(xr, &e.gate_up[j * hidden..(j + 1) * hidden]);
            let up = dot(xr, &e.gate_up[(inter + j) * hidden..(inter + j + 1) * hidden]);
            *slot = softcap(gate, caps.0) * (1.0 / (1.0 + (-gate).exp())) * softcap(up, caps.1);
        }
        for (k, o) in or.iter_mut().enumerate() {
            *o = dot(&inner, &e.down[k * inter..(k + 1) * inter]);
        }
    }
    out
}

/// The expert on the device. The products run in `act`; the gating between
/// them runs in f32.
fn gpu_expert(x: &Tensor<2>, held: &Held, inter: usize, caps: (f64, f64), act: DType) -> Tensor<2> {
    let rows = x.dims()[0];
    let both = x.clone().matmul(held.gate_up.clone()).cast(DType::F32);
    let gate = both.clone().slice([0..rows, 0..inter]);
    let up = both.slice([0..rows, inter..2 * inter]);
    let cap = |t: Tensor<2>, c: f64| t.div_scalar(c).tanh().mul_scalar(c);
    let inner = cap(gate.clone(), caps.0) * sigmoid(gate) * cap(up, caps.1);
    inner.cast(act).matmul(held.down.clone()).cast(DType::F32)
}

fn input(data: &[f32], hidden: usize, act: DType, device: &Device) -> Tensor<2> {
    Tensor::<2>::from_data(TensorData::new(data.to_vec(), [data.len() / hidden, hidden]), device).cast(act)
}

/// Burn's dequantizing of the host data, against the checkpoint's f32 decoding.
fn matrix_error(data: TensorData, want: &[f32]) -> f64 {
    let dtype = data.dtype();
    let got = Tensor::<2>::from_data(data, (&Device::flex(), dtype)).dequantize().into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    rel_rms(&got, want)
}

#[test]
#[ignore = "needs ESP_INKLING_DIR and the discrete GPU"]
fn the_gpu_probe() {
    let directory = PathBuf::from(
        std::env::var_os("ESP_INKLING_DIR").unwrap_or_else(|| r"C:\Users\mark_\Code\repos\distillery\models\inkling-2-mini".into()),
    );
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    let text = config.text_config.clone();
    let (hidden, inter) = (text.hidden_size, text.intermediate_size);
    let caps = (text.mlp_gate_softcap, text.mlp_up_softcap);
    let mut checkpoint = Checkpoint::open(&directory, &config).unwrap();
    let device = Device::wgpu(esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0);
    experts(&mut checkpoint, &device, hidden, inter, caps);
    ordinary::run(&mut checkpoint, &device, hidden);
}

fn experts(checkpoint: &mut Checkpoint, device: &Device, hidden: usize, inter: usize, caps: (f64, f64)) {
    const REPEATS: usize = 50;
    const WARMUP: usize = 5;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let x = unit_rows(&mut rng, 32, hidden);
    println!("\nB. stored-format experts on the GPU (layer 0 NVFP4, layer 20 MXFP8; both matrices as PackedU32)");
    println!("built from the stored codes and scales; w13 rows regrouped (gate rows then up rows) on the host");
    let mut build_rows = Vec::new();
    let mut error_rows = Vec::new();
    let mut time_rows = Vec::new();
    for (nv, layer, family) in [(true, 0usize, "NVFP4"), (false, 20, "MXFP8")] {
        // Matrix check against the checkpoint's f32 decoding.
        let e = checkpoint.expert(layer, 0).unwrap();
        let w13 = checkpoint.stored_matrix(layer, 0, "w13_weight").unwrap();
        let w2 = checkpoint.stored_matrix(layer, 0, "w2_weight").unwrap();
        let e13 = matrix_error(data_of(&w13, 2 * inter, hidden, nv, true).0, &e.gate_up);
        let e2 = matrix_error(data_of(&w2, hidden, inter, nv, false).0, &e.down);
        drop((w13, w2));
        println!("{family}: built matrix against Checkpoint::expert (relative RMS): w13 {e13:.2e}, w2 {e2:.2e}");
        assert!(e13.is_finite() && e2.is_finite());
        let want1 = cpu_expert(&x[..hidden], &e, hidden, inter, (caps.0 as f32, caps.1 as f32));
        let want32 = cpu_expert(&x, &e, hidden, inter, (caps.0 as f32, caps.1 as f32));
        drop(e);

        // Build facts: the mean of three whole-expert builds after one discarded
        // build (the first upload of a kind pays one-time device setup).
        drop(build(checkpoint, layer, 4, nv, hidden, inter, device));
        let mut all = Vec::new();
        for index in [1usize, 2, 3] {
            let (held, facts) = build(checkpoint, layer, index, nv, hidden, inter, device);
            drop(held);
            all.push(facts);
        }
        let mean = |f: fn(&Facts) -> f64| all.iter().map(f).sum::<f64>() / all.len() as f64;
        build_rows.push(format!(
            "{family:<7} {:>8.2} {:>10.1} {:>10.1} {:>10.1} {:>10.1} {:>11.1}",
            all[0].bytes as f64 / 1e6,
            ms(mean(|f| f.read)),
            ms(mean(|f| f.steps.regroup)),
            ms(mean(|f| f.steps.build)),
            ms(mean(|f| f.steps.upload)),
            ms(mean(|f| f.steps.regroup + f.steps.build + f.steps.upload)),
        ));

        // Eight experts held, one layer application.
        let held: Vec<Held> = (0..8).map(|i| build(checkpoint, layer, i, nv, hidden, inter, device).0).collect();
        for (act, name) in [(DType::F32, "f32"), (DType::F16, "F16")] {
            let mut errs = [f64::NAN; 2];
            let mut times = [f64::NAN; 2];
            let mut failure = None;
            for (slot, rows) in [1usize, 32].into_iter().enumerate() {
                let xs = input(&x[..rows * hidden], hidden, act, device);
                let run = || {
                    let mut sum = gpu_expert(&xs, &held[0], inter, caps, act);
                    for h in &held[1..] {
                        sum = sum + gpu_expert(&xs, h, inter, caps, act);
                    }
                    read(sum)
                };
                let result = attempt(|| {
                    // Accuracy from one expert; time from eight.
                    let one = read(gpu_expert(&xs, &held[0], inter, caps, act));
                    let err = rel_rms(&one, if rows == 1 { &want1 } else { &want32 });
                    for _ in 0..WARMUP {
                        assert!(run().iter().all(|v| v.is_finite()));
                    }
                    let started = Instant::now();
                    for _ in 0..REPEATS {
                        run();
                    }
                    (err, started.elapsed().as_secs_f64() / REPEATS as f64)
                });
                match result {
                    Ok((err, t)) => {
                        assert!(err.is_finite() && t.is_finite());
                        (errs[slot], times[slot]) = (err, t);
                    },
                    Err(m) => {
                        failure = Some(m);
                        break;
                    },
                }
            }
            match failure {
                None => {
                    error_rows.push(format!("{family:<7} {name:<4} {:>12.2e} {:>12.2e}", errs[0], errs[1]));
                    time_rows.push(format!("{family:<7} {name:<4} {:>12.2} {:>12.2}", ms(times[0]), ms(times[1])));
                },
                Some(m) => {
                    error_rows.push(format!("{family:<7} {name:<4} refused: {m}"));
                    time_rows.push(format!("{family:<7} {name:<4} refused"));
                },
            }
        }
        drop(held);
    }
    println!("\nbuild of one whole expert (w13 + w2) from stored bytes, mean of 3 experts after one discarded warm-up build; read = bytes from disk");
    println!("{:<7} {:>8} {:>10} {:>10} {:>10} {:>10} {:>11}", "stored", "MB", "read ms", "regroup ms", "build ms", "upload ms", "total ms*");
    build_rows.iter().for_each(|r| println!("{r}"));
    println!("*total = regroup + build + upload (finished on the device); read excluded");
    println!("\nexpert output error against f32 on the CPU (relative RMS, one expert, activation type in the products)");
    println!("{:<7} {:<4} {:>12} {:>12}", "stored", "act", "1 row", "32 rows");
    error_rows.iter().for_each(|r| println!("{r}"));
    println!("\ntime per 8-expert layer application, result read back, mean of {REPEATS} after {WARMUP} warm-up (ms)");
    println!("{:<7} {:<4} {:>12} {:>12}", "stored", "act", "1 row", "32 rows");
    time_rows.iter().for_each(|r| println!("{r}"));
}

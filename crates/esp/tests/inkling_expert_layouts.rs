// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! How the expert weights of Inkling 2 Mini hold up in esp's existing GPU
//! layouts (F16, Q8Block32, Q4Block32), with F32 as the cost baseline. It
//! measures error against the f32 decoding and the cost of the expert path on
//! the discrete GPU. It is the expert path alone, not whole-model tokens per
//! second.
//!
//! `ESP_INKLING_DIR=/path/to/Inkling-2-Mini cargo test --release -p esp --features inkling,decoder-flex,decoder-wgpu --test inkling_expert_layouts -- --ignored --nocapture`

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use burn::tensor::activation::sigmoid;
use burn::tensor::quantization::{QuantScheme, QuantStore, QuantValue, QuantizedBytes, ScaleDtype};
use burn::tensor::{DType, Device, Tensor, TensorData};
use esp::infer::decoder::weight_format::{WeightFormat, convert_artifact, extract};
use esp::infer::decoder::probe_gpu_adapter;
use esp::infer::inkling::{Checkpoint, Expert, InklingConfig};
use safetensors::SafeTensors;
use safetensors::tensor::{Dtype, TensorView};

#[path = "inkling_expert_layouts/stored.rs"]
mod stored;

const SAMPLE_LAYERS: [usize; 5] = [0, 7, 19, 20, 23];
const SAMPLE_EXPERTS: [usize; 4] = [0, 37, 71, 127];
const BATCH: usize = 64;
const PER_TOKEN: usize = 8;
const REPEATS: usize = 50;
const WARMUP: usize = 5;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn gaussian(&mut self) -> f32 {
        let (a, b) = (self.next(), self.next());
        ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    }
}

/// `rows` of width `width`, each scaled to unit root mean square.
fn unit_rows(rng: &mut Rng, rows: usize, width: usize) -> Vec<f32> {
    let mut out: Vec<f32> = (0..rows * width).map(|_| rng.gaussian()).collect();
    for row in out.chunks_mut(width) {
        let rms = (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / width as f64).sqrt() as f32;
        row.iter_mut().for_each(|v| *v /= rms);
    }
    out
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let diff: f64 = got.iter().zip(want).map(|(g, w)| f64::from(g - w).powi(2)).sum();
    let norm: f64 = want.iter().map(|w| f64::from(*w).powi(2)).sum();
    (diff / norm).sqrt()
}

fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The expert on the CPU in f32 (`experts_of` in the model, one expert).
fn cpu_expert(x: &[f32], e: &Expert, hidden: usize, inter: usize, caps: (f32, f32)) -> Vec<f32> {
    let rows = x.len() / hidden;
    let mut out = vec![0.0; rows * hidden];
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

/// One matrix through esp's own conversion: the bytes of the converted artifact.
fn convert(data: &[f32], rows: usize, cols: usize, format: WeightFormat) -> Vec<u8> {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(Dtype::F32, vec![rows, cols], &bytes).unwrap();
    let source = safetensors::serialize([("projection.weight", view)], None).unwrap();
    convert_artifact(&source, format).unwrap()
}

/// What the layout stores for the matrix, as f32 in `[rows, cols]` order.
fn decode(artifact: &[u8], rows: usize, cols: usize, format: WeightFormat) -> Vec<f32> {
    let tensors = SafeTensors::deserialize(artifact).unwrap();
    let view = tensors.tensor("projection.weight").unwrap();
    match format {
        WeightFormat::F32 => view.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
        WeightFormat::F16 => {
            view.data().chunks_exact(2).map(|b| half::f16::from_le_bytes(b.try_into().unwrap()).to_f32()).collect()
        },
        _ => {
            let scheme = format.scheme().unwrap();
            let data =
                TensorData::try_from_bytes_vec(view.data().to_vec(), [rows, cols], DType::QFloat(scheme)).unwrap();
            let shape = data.shape().clone();
            let (values, scales) = QuantizedBytes { bytes: data.into_bytes(), shape, scheme }.into_vec_i8();
            (0..rows * cols)
                .map(|i| values[i] as f32 * scales.block[(i / cols) * (cols / 32) + (i % cols) / 32])
                .collect()
        },
    }
}

/// The matrix on the device, `[cols, rows]` ready to multiply from the left; with its stored byte count.
fn upload(artifact: &[u8], rows: usize, cols: usize, format: WeightFormat, device: &Device) -> (Tensor<2>, usize) {
    let tensors = SafeTensors::deserialize(artifact).unwrap();
    let view = tensors.tensor("projection.weight").unwrap();
    let bytes = view.data().len();
    (extract::<2>(&view, [rows, cols], device, format, true).unwrap(), bytes)
}

struct Held {
    gate_up: Tensor<2>,
    down: Tensor<2>,
    bytes: usize,
}

fn shapes(hidden: usize, inter: usize) -> [(usize, usize); 2] {
    [(2 * inter, hidden), (hidden, inter)]
}

/// How Burn is asked to hold a matrix. `Direct` quantizes the `[in, out]`
/// matrix (blocks run along `out`, as the probe did); `Esp` quantizes the
/// `[out, in]` matrix (blocks run along `in`) and transposes on the device,
/// as esp's own loader does.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Orient {
    Direct,
    Esp,
}

#[derive(Clone, Copy)]
enum Kind {
    Esp(WeightFormat),
    Burn { scheme: QuantScheme, orient: Orient, nv: bool },
}

struct Layout {
    name: String,
    kind: Kind,
}

impl Layout {
    fn act(&self) -> DType {
        match self.kind {
            Kind::Esp(f) => f.activation_dtype(),
            Kind::Burn { .. } => DType::F32,
        }
    }
    /// The stored format whose experts this layout is measured on, if limited.
    fn only(&self) -> Option<&'static str> {
        match self.kind {
            Kind::Esp(_) => None,
            Kind::Burn { nv, .. } => Some(if nv { "Nvfp4" } else { "Mxfp8" }),
        }
    }
}

fn nvfp4(store: QuantStore) -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::E2M1)
        .with_store(store)
        .per_block([16], ScaleDtype::UE4M3)
        .per_tensor(ScaleDtype::F32)
}

fn mxfp8(store: QuantStore) -> QuantScheme {
    QuantScheme::default().with_value(QuantValue::E4M3).with_store(store).per_block([32], ScaleDtype::UE8M0)
}

fn transposed(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; data.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// Burn quantizes `data` (`[rows, cols]` = `[out, in]`) on the CPU. Returns
/// the quantized tensor in the order its orientation asks for.
fn burn_quantize(data: &[f32], rows: usize, cols: usize, scheme: &QuantScheme, orient: Orient) -> Tensor<2> {
    let cpu = Device::flex();
    let (host, shape) = match orient {
        Orient::Direct => (transposed(data, rows, cols), [cols, rows]),
        Orient::Esp => (data.to_vec(), [rows, cols]),
    };
    Tensor::<2>::from_data(TensorData::new(host, shape), &cpu).quantize_dynamic(scheme)
}

/// What Burn stored, read back as f32 in `[rows, cols]` order.
fn burn_decode(q: Tensor<2>, rows: usize, cols: usize, orient: Orient) -> Vec<f32> {
    let values = q.dequantize().into_data().convert::<f32>().try_to_vec::<f32>().unwrap();
    match orient {
        Orient::Direct => transposed(&values, cols, rows),
        Orient::Esp => values,
    }
}

/// The matrix on the device, `[in, out]`, with its stored byte count and the host seconds.
fn burn_matrix(data: &[f32], rows: usize, cols: usize, scheme: &QuantScheme, orient: Orient, device: &Device) -> (Tensor<2>, usize, f64) {
    let started = Instant::now();
    let q = burn_quantize(data, rows, cols, scheme, orient);
    let converted = started.elapsed().as_secs_f64();
    let bytes = q.clone().into_data().bytes().len();
    let on = q.to_device(device);
    let on = if orient == Orient::Esp { on.transpose() } else { on };
    (on, bytes, converted)
}

/// Weight error of the layout over both matrices (the worse one).
fn weight_error(layout: &Layout, e: &Expert, hidden: usize, inter: usize) -> f64 {
    let mut worst = 0.0f64;
    for (data, (rows, cols)) in [(&e.gate_up, shapes(hidden, inter)[0]), (&e.down, shapes(hidden, inter)[1])] {
        let decoded = match layout.kind {
            Kind::Esp(format) => decode(&convert(data, rows, cols, format), rows, cols, format),
            Kind::Burn { scheme, orient, .. } => {
                burn_decode(burn_quantize(data, rows, cols, &scheme, orient), rows, cols, orient)
            },
        };
        worst = worst.max(rel_rms(&decoded, data));
    }
    worst
}

/// Make the expert in the layout on the device; returns host convert seconds
/// and total seconds (convert, upload, finish).
fn make(layout: &Layout, e: &Expert, hidden: usize, inter: usize, device: &Device) -> (Held, f64, f64) {
    let [(gr, gc), (dr, dc)] = shapes(hidden, inter);
    let started = Instant::now();
    let (gate_up, down, bytes, converted) = match layout.kind {
        Kind::Esp(format) => {
            let a = convert(&e.gate_up, gr, gc, format);
            let b = convert(&e.down, dr, dc, format);
            let converted = started.elapsed().as_secs_f64();
            let (gate_up, ab) = upload(&a, gr, gc, format, device);
            let (down, bb) = upload(&b, dr, dc, format, device);
            (gate_up, down, ab + bb, converted)
        },
        Kind::Burn { scheme, orient, .. } => {
            let (gate_up, ab, ca) = burn_matrix(&e.gate_up, gr, gc, &scheme, orient, device);
            let (down, bb, cb) = burn_matrix(&e.down, dr, dc, &scheme, orient, device);
            (gate_up, down, ab + bb, ca + cb)
        },
    };
    device.sync().expect("sync");
    (Held { gate_up, down, bytes }, converted, started.elapsed().as_secs_f64())
}

/// The expert on the device. The matrix products run in the layout's own
/// activation type; the gating arithmetic between them runs in f32.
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

fn read(t: Tensor<2>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

/// Run `f`; a panic comes back as its message.
fn attempt<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|p| {
        let m = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
        format!("panicked: {}", m.unwrap_or_else(|| "(no message)".into()).replace('\n', " | "))
    })
}

/// Try every Burn scheme and storage on a small matrix against f32 on the
/// GPU; the combinations that multiply correctly come back as layouts.
fn burn_layouts(device: &Device) -> Vec<Layout> {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let (out, inn) = (256usize, 128usize);
    let w: Vec<f32> = (0..out * inn).map(|_| rng.gaussian() * 0.05).collect();
    let x = unit_rows(&mut rng, 3, inn);
    let want: Vec<f32> = (0..3)
        .flat_map(|r| (0..out).map(move |o| (r, o)))
        .map(|(r, o)| dot(&x[r * inn..(r + 1) * inn], &w[o * inn..(o + 1) * inn]))
        .collect();
    let stores = [("u32", QuantStore::PackedU32(0)), ("packed-native", QuantStore::PackedNative(0)), ("native", QuantStore::Native)];
    let mut found = Vec::new();
    println!("Burn schemes on a [out {out}, in {inn}] matrix, 3 rows, GPU, against f32 (relative RMS):");
    for (nv, family) in [(true, "nvfp4"), (false, "mxfp8")] {
        for (store_name, store) in stores {
            let scheme = if nv { nvfp4(store) } else { mxfp8(store) };
            let says = device.supports_dtype(DType::QFloat(scheme));
            for orient in [Orient::Direct, Orient::Esp] {
                let label = format!("{family} {store_name} {orient:?}");
                let result = attempt(|| {
                    let (t, bytes, _) = burn_matrix(&w, out, inn, &scheme, orient, device);
                    let x = Tensor::<2>::from_data(TensorData::new(x.clone(), [3, inn]), device);
                    let got = read(x.matmul(t));
                    (rel_rms(&got, &want), bytes)
                });
                let verdict = match &result {
                    Ok((err, bytes)) if err.is_finite() && *err < 0.5 => {
                        found.push(Layout {
                            name: format!("{} {} {}", if nv { "nv" } else { "mx" }, match store_name { "u32" => "u32", "native" => "nat", _ => "pn" }, if orient == Orient::Direct { "d" } else { "e" }),
                            kind: Kind::Burn { scheme, orient, nv },
                        });
                        format!("multiplies correctly, error {err:.3e}, {bytes} bytes stored (f32 {})", out * inn * 4)
                    },
                    Ok((err, bytes)) => format!("wrong answer, error {err:.3e}, {bytes} bytes"),
                    Err(m) => m.clone(),
                };
                println!("  {label:28} supports_dtype={says:5}  {verdict}");
            }
        }
    }
    found
}

fn mean_worst(v: &[f64]) -> (f64, f64) {
    (v.iter().sum::<f64>() / v.len() as f64, v.iter().cloned().fold(0.0, f64::max))
}

fn ms(seconds: f64) -> f64 {
    seconds * 1e3
}

#[test]
#[ignore = "needs ESP_INKLING_DIR and the discrete GPU"]
fn expert_layouts_compared() {
    let directory = PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR must be set"));
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    let text = config.text_config.clone();
    let (hidden, inter) = (text.hidden_size, text.intermediate_size);
    let caps = (text.mlp_gate_softcap, text.mlp_up_softcap);
    let mut checkpoint = Checkpoint::open(&directory, &config).unwrap();
    let device = Device::wgpu(esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0);
    match probe_gpu_adapter(esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0) {
        Ok(facts) => println!("adapter: {facts}"),
        Err(error) => println!("adapter probe failed: {error:?}"),
    }
    let mut layouts: Vec<Layout> = [WeightFormat::F32, WeightFormat::F16, WeightFormat::Q8Block32, WeightFormat::Q4Block32]
        .into_iter()
        .map(|f| Layout { name: short(f).into(), kind: Kind::Esp(f) })
        .collect();
    for layout in &layouts {
        if let Kind::Esp(format) = layout.kind {
            format.validate_device(&device).unwrap_or_else(|e| panic!("{format:?}: {e:?}"));
        }
    }
    layouts.extend(burn_layouts(&device));
    println!();

    // Accuracy and move cost over the sample, one expert decoded at a time.
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let x = unit_rows(&mut rng, BATCH, hidden);
    let mut weight_err: BTreeMap<(String, usize), Vec<f64>> = BTreeMap::new();
    let mut output_err: BTreeMap<(String, usize), Vec<f64>> = BTreeMap::new();
    let mut moves: BTreeMap<usize, (Vec<f64>, Vec<f64>, usize)> = BTreeMap::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for &layer in &SAMPLE_LAYERS {
        let stored = format!("{:?}", checkpoint.expert_format(layer).unwrap());
        for &index in &SAMPLE_EXPERTS {
            let e = checkpoint.expert(layer, index).unwrap();
            *counts.entry(stored.clone()).or_default() += 1;
            let want = cpu_expert(&x, &e, hidden, inter, (caps.0 as f32, caps.1 as f32));
            for (li, layout) in layouts.iter().enumerate() {
                if layout.only().is_some_and(|only| only != stored) {
                    continue;
                }
                let key = (stored.clone(), li);
                weight_err.entry(key.clone()).or_default().push(weight_error(layout, &e, hidden, inter));
                let (held, converted, total) = make(layout, &e, hidden, inter, &device);
                let entry = moves.entry(li).or_default();
                entry.0.push(converted);
                entry.1.push(total);
                entry.2 = held.bytes;
                let got = read(gpu_expert(&input(&x, hidden, layout.act(), &device), &held, inter, caps, layout.act()));
                output_err.entry(key).or_default().push(rel_rms(&got, &want));
            }
        }
    }

    // Time for one layer application: 8 experts held, 1 row and 32 rows.
    let mut speed: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for (li, layout) in layouts.iter().enumerate() {
        let layer = if layout.only() == Some("Mxfp8") { 20 } else { 0 };
        let held: Vec<Held> = (0..PER_TOKEN)
            .map(|i| make(layout, &checkpoint.expert(layer, i).unwrap(), hidden, inter, &device).0)
            .collect();
        device.sync().expect("sync");
        let mut times = [0.0; 2];
        for (slot, rows) in [1usize, 32].into_iter().enumerate() {
            let x = input(&x[..rows * hidden], hidden, layout.act(), &device);
            let run = || {
                let mut sum = gpu_expert(&x, &held[0], inter, caps, layout.act());
                for h in &held[1..] {
                    sum = sum + gpu_expert(&x, h, inter, caps, layout.act());
                }
                let out = read(sum);
                assert!(out.iter().all(|v| v.is_finite()), "{} gave a non-finite output", layout.name);
            };
            for _ in 0..WARMUP {
                run();
            }
            let started = Instant::now();
            for _ in 0..REPEATS {
                run();
            }
            times[slot] = started.elapsed().as_secs_f64() / REPEATS as f64;
        }
        speed.insert(li, (times[0], times[1]));
    }

    println!("experts sampled per stored format: {counts:?}");
    println!("relative RMS, mean / worst over the experts of that stored format; Burn rows use only their own stored format");
    println!("(weights: the worse of gate_up and down per expert; output: GPU path, {BATCH} rows, against f32 on the CPU)");
    println!("name: nv/mx = Burn NVFP4/MXFP8; u32/nat/pn = PackedU32/Native/PackedNative; d/e = Direct/Esp orientation");
    println!("{:<8} {:<10} {:>10} {:>10} {:>10} {:>10}", "stored", "layout", "w mean", "w worst", "o mean", "o worst");
    for (key, werr) in &weight_err {
        let oerr = &output_err[key];
        let (wm, ww) = mean_worst(werr);
        let (om, ow) = mean_worst(oerr);
        println!("{:<8} {:<10} {:>10.2e} {:>10.2e} {:>10.2e} {:>10.2e}", key.0, layouts[key.1].name, wm, ww, om, ow);
        for v in [wm, ww, om, ow] {
            assert!(v.is_finite());
        }
    }
    println!("\nexpert path on the GPU, one layer application = {PER_TOKEN} experts, result read back, mean of {REPEATS} after {WARMUP} warm-up");
    println!(
        "{:<10} {:<7} {:>10} {:>12} {:>12} {:>12} {:>12}",
        "layout", "from", "MB/expert", "convert ms", "move ms", "1 row ms", "32 rows ms"
    );
    for (li, layout) in layouts.iter().enumerate() {
        let (converted, total, bytes) = &moves[&li];
        let (c, t) = (converted.iter().sum::<f64>() / converted.len() as f64, total.iter().sum::<f64>() / total.len() as f64);
        let (one, many) = speed[&li];
        println!(
            "{:<10} {:<7} {:>10.2} {:>12.2} {:>12.2} {:>12.2} {:>12.2}",
            layout.name,
            layout.only().unwrap_or("both"),
            *bytes as f64 / 1e6,
            ms(c),
            ms(t),
            ms(one),
            ms(many)
        );
        for v in [c, t, one, many] {
            assert!(v.is_finite());
        }
    }
    println!("move = convert + upload + finish, for gate_up and down, averaged over the sampled experts of that layout (see counts above)");
    println!("1 row / 32 rows: layer 0 experts 0..7 (NVFP4 stored); MXFP8 Burn rows use layer 20 experts 0..7");
    println!("this is the expert path alone, not whole-model tokens per second");
    stored::stored_rows(&mut checkpoint, &device, hidden, inter);
}

fn short(format: WeightFormat) -> &'static str {
    match format {
        WeightFormat::F32 => "f32",
        WeightFormat::F16 => "f16",
        WeightFormat::Q8Block32 => "q8b32",
        WeightFormat::Q4Block32 => "q4b32",
        WeightFormat::Bf16 => "bf16",
    }
}

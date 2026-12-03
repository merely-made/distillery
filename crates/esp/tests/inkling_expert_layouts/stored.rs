// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Burn tensors built from the checkpoint's own codes and scales, beside the same matrix requantized.

use std::time::Instant;

use burn::tensor::quantization::{QuantScheme, QuantStore};
use burn::tensor::{Device, Tensor, TensorData};
use esp::infer::inkling::Checkpoint;
use esp::infer::inkling::checkpoint::StoredMatrix;
use esp::infer::inkling::quant::e4m3;

use super::{BATCH, Orient, Rng, SAMPLE_EXPERTS, attempt, burn_decode, burn_quantize, dot, ms, mxfp8, nvfp4, read, rel_rms, unit_rows};

/// Burn tensor data built straight from the checkpoint's codes and scales:
/// no requantizing. Returns it with the seconds spent unpacking the codes
/// and the seconds for the whole build.
fn from_stored(s: &StoredMatrix, rows: usize, cols: usize, nv: bool) -> (TensorData, f64, f64) {
    let started = Instant::now();
    let (values, scales, scheme, global): (Vec<i8>, Vec<f32>, QuantScheme, Option<f32>) = if nv {
        let v = s.codes.iter().flat_map(|b| [(b & 0xF) as i8, (b >> 4) as i8]).collect();
        (v, s.scales.iter().map(|&b| e4m3(b)).collect(), nvfp4(QuantStore::PackedU32(0)), s.factor)
    } else {
        let v = s.codes.iter().map(|&b| b as i8).collect();
        let p2 = |b: u8| f32::from_bits(if b == 0 { 1 << 22 } else { u32::from(b) << 23 });
        (v, s.scales.iter().map(|&b| p2(b)).collect(), mxfp8(QuantStore::PackedU32(0)), None)
    };
    let unpacked = started.elapsed().as_secs_f64();
    let data = TensorData::quantized::<i8, _>(values, [rows, cols], scheme, &scales, global);
    (data, unpacked, started.elapsed().as_secs_f64())
}

/// One route's numbers for one matrix: bytes, unpack s, build s, move s,
/// weight rms error, weight max abs error, output error.
type Route = [f64; 7];

/// Move `data` to the device, multiply `xg` by it, and measure it against
/// `down` (its f32 decoding) and `want` (the f32 product).
fn run_route(
    data: TensorData,
    (unpack, build): (f64, f64),
    decoded: &[f32],
    down: &[f32],
    xg: &Tensor<2>,
    want: &[f32],
    device: &Device,
) -> Route {
    let bytes = data.as_bytes().len();
    let dtype = data.dtype();
    let started = Instant::now();
    let on = Tensor::<2>::from_data(data, (device, dtype)).transpose();
    device.sync().expect("sync");
    let moved = started.elapsed().as_secs_f64();
    let got = read(xg.clone().matmul(on));
    let max_abs = decoded.iter().zip(down).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    [bytes as f64, unpack, build, moved, rel_rms(decoded, down), f64::from(max_abs), rel_rms(&got, want)]
}

/// The down matrix (`w2_weight`) built from stored codes and scales, against
/// the same matrix requantized by Burn from the f32 decoding.
pub fn stored_rows(checkpoint: &mut Checkpoint, device: &Device, hidden: usize, inter: usize) {
    println!("\nBurn PackedU32 tensors for w2_weight (the down matrix [{hidden}, {inter}]), mean over {} experts", SAMPLE_EXPERTS.len());
    println!("from stored = checkpoint codes and scales into TensorData::quantized (unpack to one i8 each, Burn repacks); requantized = quantize_dynamic of the f32 decoding");
    println!("move = upload + transpose + finish; w err = Burn's dequantize against Checkpoint::expert's f32 decoding; o err = GPU product of {BATCH} rows against f32 on the CPU");
    println!(
        "{:<12} {:<12} {:>7} {:>9} {:>9} {:>8} {:>10} {:>10} {:>10}",
        "stored", "route", "MB", "unpack ms", "build ms", "move ms", "w rms err", "w max abs", "o err"
    );
    let mut rng = Rng(0xABCD_EF01_2345_6789);
    let x = unit_rows(&mut rng, BATCH, inter);
    let xg = Tensor::<2>::from_data(TensorData::new(x.clone(), [BATCH, inter]), device);
    for (nv, layer, family) in [(true, 0usize, "NVFP4"), (false, 20, "MXFP8")] {
        let mut routes: [Vec<Route>; 2] = [Vec::new(), Vec::new()];
        for &index in &SAMPLE_EXPERTS {
            let stored = checkpoint.stored_matrix(layer, index, "w2_weight").unwrap();
            let down = checkpoint.expert(layer, index).unwrap().down;
            let want: Vec<f32> = (0..BATCH)
                .flat_map(|r| (0..hidden).map(move |k| (r, k)))
                .map(|(r, k)| dot(&x[r * inter..(r + 1) * inter], &down[k * inter..(k + 1) * inter]))
                .collect();
            let scheme = if nv { nvfp4(QuantStore::PackedU32(0)) } else { mxfp8(QuantStore::PackedU32(0)) };
            let cpu = Device::flex();
            let direct = attempt(|| {
                let (data, unpack, build) = from_stored(&stored, hidden, inter, nv);
                let dtype = data.dtype();
                let decoded = Tensor::<2>::from_data(data.clone(), (&cpu, dtype))
                    .dequantize()
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .unwrap();
                run_route(data, (unpack, build), &decoded, &down, &xg, &want, device)
            });
            let requant = attempt(|| {
                let started = Instant::now();
                let q = burn_quantize(&down, hidden, inter, &scheme, Orient::Esp);
                let build = started.elapsed().as_secs_f64();
                let decoded = burn_decode(q.clone(), hidden, inter, Orient::Esp);
                run_route(q.into_data(), (0.0, build), &decoded, &down, &xg, &want, device)
            });
            for (slot, result) in [direct, requant].into_iter().enumerate() {
                match result {
                    Ok(route) => routes[slot].push(route),
                    Err(m) => println!("  {family} layer {layer} expert {index} route {slot}: {m}"),
                }
            }
        }
        for (slot, name) in ["from stored", "requantized"].into_iter().enumerate() {
            let all = &routes[slot];
            if all.is_empty() {
                println!("{family:<12} {name:<12} failed");
                continue;
            }
            let mean = |k: usize| all.iter().map(|r| r[k]).sum::<f64>() / all.len() as f64;
            let worst = |k: usize| all.iter().map(|r| r[k]).fold(0.0, f64::max);
            println!(
                "{:<12} {:<12} {:>7.2} {:>9.2} {:>9.2} {:>8.2} {:>10.2e} {:>10.2e} {:>10.2e}",
                format!("{family}-stored"),
                name,
                mean(0) / 1e6,
                ms(mean(1)),
                ms(mean(2)),
                ms(mean(3)),
                worst(4),
                worst(5),
                worst(6)
            );
            for k in 0..7 {
                assert!(mean(k).is_finite());
            }
        }
    }
    println!("w rms err, w max abs and o err are the worst over the experts; the rest are means");
}

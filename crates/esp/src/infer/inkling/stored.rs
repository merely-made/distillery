// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! An expert as the checkpoint stores it, built into Burn's packed NVFP4 or
//! MXFP8 tensors from the file's own codes and scales. The gate-and-up rows,
//! stored alternating, are regrouped to every gate row, then every up row.

use burn::tensor::quantization::{QuantScheme, QuantStore, QuantValue, ScaleDtype};
use burn::tensor::{Device, Tensor, TensorData};

use super::checkpoint::StoredMatrix;
use super::experts::ExpertTensors;
use super::names::ExpertFormat;
use super::probe::{self, Cat};
use super::quant::{MXFP8_BLOCK, NVFP4_BLOCK, e4m3};
use super::{Checkpoint, bad_weights};
use crate::infer::InferError;

/// Bytes Burn holds for `values` weights of a stored format (codes, scales
/// and the tensor scale), or `None` for a format that is not held as stored.
pub(super) fn bytes_held(format: Option<ExpertFormat>, values: usize) -> Option<usize> {
    match format? {
        ExpertFormat::Nvfp4 => Some(values / 2 + values / NVFP4_BLOCK + 8),
        ExpertFormat::Mxfp8 => Some(values + values / MXFP8_BLOCK),
        ExpertFormat::Float(_) => None,
    }
}

fn nvfp4() -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::E2M1)
        .with_store(QuantStore::PackedU32(0))
        .per_block([NVFP4_BLOCK as u8], ScaleDtype::UE4M3)
        .per_tensor(ScaleDtype::F32)
}

fn mxfp8() -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::E4M3)
        .with_store(QuantStore::PackedU32(0))
        .per_block([MXFP8_BLOCK as u8], ScaleDtype::UE8M0)
}

/// Rows stored alternating (gate, up, gate, up, ...) as every gate row, then
/// every up row. `bytes` holds `rows` rows of `row_bytes` each.
fn regroup(bytes: &[u8], rows: usize, row_bytes: usize) -> Vec<u8> {
    let half = rows / 2;
    let mut out = vec![0u8; bytes.len()];
    for (row, values) in bytes.chunks_exact(row_bytes).enumerate() {
        let target = (row % 2) * half + row / 2;
        out[target * row_bytes..][..row_bytes].copy_from_slice(values);
    }
    out
}

fn data_of(s: &StoredMatrix, rows: usize, cols: usize, nvfp: bool, regrouped: bool) -> TensorData {
    let (code_row, scale_row) = if nvfp { (cols / 2, cols / NVFP4_BLOCK) } else { (cols, cols / MXFP8_BLOCK) };
    let regroup_span = probe::span(Cat::Regroup);
    let (codes, scales) = if regrouped {
        (regroup(&s.codes, rows, code_row), regroup(&s.scales, rows, scale_row))
    } else {
        (s.codes.clone(), s.scales.clone())
    };
    drop(regroup_span);
    let unpack_span = probe::span(Cat::Unpack);
    if nvfp {
        // One code a byte for Burn's constructor; it packs them again.
        let values: Vec<i8> = codes.iter().flat_map(|b| [(b & 0xF) as i8, (b >> 4) as i8]).collect();
        let scales: Vec<f32> = scales.iter().map(|&b| e4m3(b)).collect();
        drop(unpack_span);
        let _span = probe::span(Cat::Quantize);
        TensorData::quantized::<i8, _>(values, [rows, cols], nvfp4(), &scales, s.factor)
    } else {
        let values: Vec<i8> = codes.iter().map(|&b| b as i8).collect();
        let power = |b: u8| f32::from_bits(if b == 0 { 1 << 22 } else { u32::from(b) << 23 });
        let scales: Vec<f32> = scales.iter().map(|&b| power(b)).collect();
        drop(unpack_span);
        let _span = probe::span(Cat::Quantize);
        TensorData::quantized::<i8, _>(values, [rows, cols], mxfp8(), &scales, None)
    }
}

/// The matrix on the device as `[in, out]`.
fn upload(data: TensorData, device: &Device) -> Tensor<2> {
    let dtype = data.dtype();
    Tensor::<2>::from_data(data, (device, dtype)).transpose()
}

/// One expert of an NVFP4 or MXFP8 layer on the device, as stored.
pub(super) fn build(
    checkpoint: &mut Checkpoint,
    layer: usize,
    expert: usize,
    device: &Device,
) -> Result<ExpertTensors, InferError> {
    let text = &checkpoint.config().text_config;
    let (hidden, inter) = (text.hidden_size, text.intermediate_size);
    let nvfp = match checkpoint.expert_format(layer) {
        Some(ExpertFormat::Nvfp4) => true,
        Some(ExpertFormat::Mxfp8) => false,
        _ => return Err(bad_weights(format!("layer {layer} is not stored as NVFP4 or MXFP8"))),
    };
    let (w13, w2) = {
        let _span = probe::span(Cat::MissRead);
        (
            checkpoint.stored_matrix(layer, expert, "w13_weight")?,
            checkpoint.stored_matrix(layer, expert, "w2_weight")?,
        )
    };
    let (gate_up, down) = {
        let _span = probe::span(Cat::MissBuild);
        (data_of(&w13, 2 * inter, hidden, nvfp, true), data_of(&w2, hidden, inter, nvfp, false))
    };
    let _span = probe::span(Cat::MissUpload);
    Ok(ExpertTensors { gate_up: upload(gate_up, device), down: upload(down, device) })
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! An expert as the checkpoint stores it, laid straight into Burn's packed
//! NVFP4 or MXFP8 byte layout (what `QuantizedBytes::new` writes) from the
//! file's own codes and scales, with no one-byte-per-value detour. The
//! gate-and-up rows, stored alternating, are regrouped to every gate row, then
//! every up row. `tests/inkling_direct_bytes.rs` holds the layout to Burn's.
//!
//! The layout, for a `[rows, cols]` matrix packed along its rows: the codes
//! (NVFP4 two to a byte, low nibble first, as the file has them; MXFP8 a byte
//! each), zero padding to 4 bytes, the block scales one byte each in row-major
//! order, padding to 4 bytes, then NVFP4's tensor factor as an f32.

use burn::tensor::quantization::{QuantScheme, QuantStore, QuantValue, ScaleDtype};
use burn::tensor::{DType, Device, Tensor, TensorData};

use super::checkpoint::StoredMatrix;
use super::experts::ExpertTensors;
use super::names::ExpertFormat;
use super::probe::{self, Cat};
use super::quant::{MXFP8_BLOCK, NVFP4_BLOCK};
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

/// Append `rows` rows of `row_bytes` from `src`; regrouped, every even row
/// goes in the first half and every odd row in the second (gate rows, then up
/// rows, of rows stored alternating).
fn append(out: &mut Vec<u8>, src: &[u8], row_bytes: usize, regrouped: bool) {
    if !regrouped {
        out.extend_from_slice(src);
        return;
    }
    let start = out.len();
    out.resize(start + src.len(), 0);
    let half = src.len() / row_bytes / 2;
    for (row, values) in src.chunks_exact(row_bytes).enumerate() {
        let target = (row % 2) * half + row / 2;
        out[start + target * row_bytes..][..row_bytes].copy_from_slice(values);
    }
}

fn pad(out: &mut Vec<u8>) {
    out.resize(out.len().next_multiple_of(align_of::<f32>()), 0);
}

/// The matrix as Burn's tensor data, `[rows, cols]`, built directly from the
/// stored codes and scales; `regrouped` regroups gate-and-up rows.
#[doc(hidden)]
pub fn direct_data(
    s: &StoredMatrix,
    rows: usize,
    cols: usize,
    format: ExpertFormat,
    regrouped: bool,
) -> Result<TensorData, InferError> {
    let (scheme, code_row, scale_row) = match format {
        ExpertFormat::Nvfp4 if cols.is_multiple_of(NVFP4_BLOCK) => (nvfp4(), cols / 2, cols / NVFP4_BLOCK),
        ExpertFormat::Mxfp8 if cols.is_multiple_of(MXFP8_BLOCK) => (mxfp8(), cols, cols / MXFP8_BLOCK),
        _ => return Err(bad_weights(format!("{format:?} rows of {cols} are not whole blocks"))),
    };
    let factor = s.factor.filter(|_| matches!(format, ExpertFormat::Nvfp4));
    if s.codes.len() != rows * code_row
        || s.scales.len() != rows * scale_row
        || (regrouped && !rows.is_multiple_of(2))
        || factor.is_some() != matches!(format, ExpertFormat::Nvfp4)
    {
        return Err(bad_weights(format!("a stored {rows} by {cols} {format:?} matrix is the wrong size")));
    }
    let mut out = Vec::with_capacity(s.codes.len() + s.scales.len() + 12);
    append(&mut out, &s.codes, code_row, regrouped);
    pad(&mut out);
    append(&mut out, &s.scales, scale_row, regrouped);
    pad(&mut out);
    if let Some(factor) = factor {
        out.extend_from_slice(&factor.to_ne_bytes());
    }
    TensorData::try_from_bytes_vec(out, [rows, cols], DType::QFloat(scheme))
        .map_err(|error| bad_weights(format!("a stored matrix does not fit Burn's layout: {error}")))
}

/// One expert as host bytes in Burn's layout, ready to upload.
pub(super) struct HostExpert {
    gate_up: TensorData,
    down: TensorData,
}

impl HostExpert {
    /// Bytes held (the two matrices' packed bytes).
    pub(super) fn bytes(&self) -> usize {
        self.gate_up.as_bytes().len() + self.down.as_bytes().len()
    }

    /// The expert on the device. The host bytes are copied (one memcpy of the
    /// 4.5 or 8.2 MB), so they stay.
    pub(super) fn upload(&self, device: &Device) -> ExpertTensors {
        let _span = probe::span(Cat::MissUpload);
        ExpertTensors { gate_up: to_device(self.gate_up.clone(), device), down: to_device(self.down.clone(), device) }
    }

    /// The expert on the device, consuming the host bytes (no copy).
    pub(super) fn into_device(self, device: &Device) -> ExpertTensors {
        let _span = probe::span(Cat::MissUpload);
        ExpertTensors { gate_up: to_device(self.gate_up, device), down: to_device(self.down, device) }
    }
}

/// The matrix on the device as `[in, out]`.
fn to_device(data: TensorData, device: &Device) -> Tensor<2> {
    let dtype = data.dtype();
    Tensor::<2>::from_data(data, (device, dtype)).transpose()
}

/// One expert of an NVFP4 or MXFP8 layer read from the file, as stored.
pub(super) fn build(checkpoint: &mut Checkpoint, layer: usize, expert: usize) -> Result<HostExpert, InferError> {
    let text = &checkpoint.config().text_config;
    let (hidden, inter) = (text.hidden_size, text.intermediate_size);
    let format = match checkpoint.expert_format(layer) {
        Some(format @ (ExpertFormat::Nvfp4 | ExpertFormat::Mxfp8)) => format,
        _ => return Err(bad_weights(format!("layer {layer} is not stored as NVFP4 or MXFP8"))),
    };
    let (w13, w2) = {
        let _span = probe::span(Cat::MissRead);
        (
            checkpoint.stored_matrix(layer, expert, "w13_weight")?,
            checkpoint.stored_matrix(layer, expert, "w2_weight")?,
        )
    };
    let _span = probe::span(Cat::MissBuild);
    Ok(HostExpert {
        gate_up: direct_data(&w13, 2 * inter, hidden, format, true)?,
        down: direct_data(&w2, hidden, inter, format, false)?,
    })
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Stage protocol v2 (inkling-body D53): a named list of f32 tensors, used by
//! every body. Little-endian throughout:
//!
//! ```text
//! u8 version (2) | u32 count | count x (u8 name length | name | u8 rank |
//!                                       rank x u64 dimension | f32 values)
//! ```
//!
//! Values are lossless f32 (half values widen exactly); a non-finite value,
//! a name the reader does not expect, a zero dimension, a rank over four or
//! a frame over its byte limit is refused.

use burn::tensor::{DType, Device, Tensor, TensorData};
use serde::{Deserialize, Serialize};

use super::super::WeightFormat;
use crate::infer::InferError;

/// The version byte that opens every frame.
pub const STAGE_WIRE_VERSION: u8 = 2;
/// The rows between layers.
pub const HIDDEN: &str = "hidden";
/// A llama chain's last-position scores.
pub const SCORES: &str = "scores";
/// Longest tensor name.
const NAME_LIMIT: usize = 32;
/// Highest tensor rank.
const RANK_LIMIT: usize = 4;

/// One tensor of a frame, on the host.
#[derive(Clone, Debug, PartialEq)]
pub struct NamedTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

/// What a frame may hold, beside its byte limit.
#[derive(Clone, Copy, Debug)]
pub struct WireLimits<'a> {
    /// The names a reader takes; any other is refused. A name may repeat.
    pub names: &'a [&'a str],
    /// Most tensors in one frame.
    pub max_tensors: usize,
    /// Most bytes in one frame.
    pub max_bytes: usize,
}

fn refused(detail: impl std::fmt::Display) -> InferError {
    InferError::InvalidRequest(format!("stage wire: {detail}"))
}

impl NamedTensor {
    /// A device tensor read back as f32.
    pub fn of<const D: usize>(name: &str, tensor: Tensor<D>) -> Result<Self, InferError> {
        let shape = tensor.dims().to_vec();
        let values = tensor
            .cast(DType::F32)
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|e| InferError::Backend(format!("stage readback: {e}")))?;
        Ok(Self { name: name.into(), shape, values })
    }

    /// The tensor on `device`, in f32; refused when its rank is not `D`.
    pub fn tensor<const D: usize>(self, device: &Device) -> Result<Tensor<D>, InferError> {
        let shape: [usize; D] = self
            .shape
            .as_slice()
            .try_into()
            .map_err(|_| refused(format!("{} has rank {}, not {D}", self.name, self.shape.len())))?;
        Ok(Tensor::from_data(TensorData::new(self.values, shape), device))
    }
}

/// Bytes of one tensor's record, or `None` on overflow.
fn record_bytes(name: &str, shape: &[usize]) -> Option<usize> {
    let values = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
    values
        .checked_mul(4)?
        .checked_add(2 + name.len() + 8 * shape.len())
}

/// Encode `tensors` as one v2 frame of at most `limit` bytes.
pub fn encode_tensors(tensors: &[NamedTensor], limit: usize) -> Result<Vec<u8>, InferError> {
    let mut total = 5usize;
    for t in tensors {
        if t.name.is_empty() || t.name.len() > NAME_LIMIT || !t.name.is_ascii() {
            return Err(refused("tensor name"));
        }
        if t.shape.is_empty() || t.shape.len() > RANK_LIMIT || t.shape.contains(&0) {
            return Err(refused(format!("{} shape {:?}", t.name, t.shape)));
        }
        if t.shape.iter().product::<usize>() != t.values.len() {
            return Err(refused(format!("{} values disagree with its shape", t.name)));
        }
        if t.values.iter().any(|v| !v.is_finite()) {
            return Err(InferError::Backend(format!("nonfinite stage values in {}", t.name)));
        }
        total = record_bytes(&t.name, &t.shape)
            .and_then(|n| total.checked_add(n))
            .ok_or_else(|| refused("frame size overflow"))?;
    }
    if total > limit || u32::try_from(tensors.len()).is_err() {
        return Err(refused("frame over its byte budget"));
    }
    let mut out = Vec::with_capacity(total);
    out.push(STAGE_WIRE_VERSION);
    out.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    for t in tensors {
        out.push(t.name.len() as u8);
        out.extend_from_slice(t.name.as_bytes());
        out.push(t.shape.len() as u8);
        for &d in &t.shape {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for v in &t.values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    Ok(out)
}

/// A cursor that refuses reading past the end.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], InferError> {
        if n > self.0.len() {
            return Err(refused("truncated frame"));
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }
    fn u8(&mut self) -> Result<u8, InferError> {
        Ok(self.take(1)?[0])
    }
}

/// Decode one v2 frame within `limits`.
pub fn decode_tensors(bytes: &[u8], limits: WireLimits<'_>) -> Result<Vec<NamedTensor>, InferError> {
    if bytes.len() > limits.max_bytes {
        return Err(refused("frame over its byte budget"));
    }
    let mut r = Reader(bytes);
    if r.u8()? != STAGE_WIRE_VERSION {
        return Err(refused("unknown version"));
    }
    let count = u32::from_le_bytes(r.take(4)?.try_into().unwrap()) as usize;
    if count == 0 || count > limits.max_tensors {
        return Err(refused(format!("{count} tensors")));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let length = r.u8()? as usize;
        let name = std::str::from_utf8(r.take(length)?).map_err(|_| refused("tensor name"))?;
        if !limits.names.contains(&name) {
            return Err(refused(format!("unknown tensor {name:?}")));
        }
        let rank = r.u8()? as usize;
        if rank == 0 || rank > RANK_LIMIT {
            return Err(refused(format!("{name} rank {rank}")));
        }
        let mut shape = Vec::with_capacity(rank);
        for _ in 0..rank {
            let d = u64::from_le_bytes(r.take(8)?.try_into().unwrap());
            shape.push(usize::try_from(d).ok().filter(|&d| d > 0).ok_or_else(|| refused(format!("{name} dimension")))?);
        }
        let values = shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| refused("frame size overflow"))?;
        let values: Vec<f32> = r
            .take(values)?
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(refused(format!("nonfinite values in {name}")));
        }
        out.push(NamedTensor { name: name.into(), shape, values });
    }
    if !r.0.is_empty() {
        return Err(refused("trailing bytes"));
    }
    Ok(out)
}

/// What a host passes a stage beside the tensors of one call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireCall {
    /// The run the stage's state belongs to; a read at 0 starts a new one.
    pub run: u64,
    /// The position the call starts at (a rewind: the state's end).
    pub start: usize,
    /// Return the states a draft head reads (Inkling).
    pub capture: bool,
}

/// A stage as a host serves it over protocol v2.
pub trait ServedStage: Send {
    /// Read one frame, run, and answer with one frame of at most `limit`.
    fn forward_wire(&self, call: WireCall, bytes: &[u8], limit: usize) -> Result<Vec<u8>, InferError>;
    /// Drop positions after `to`. Stages that cannot rewind refuse.
    fn rewind(&self, _call: WireCall, _to: usize) -> Result<(), InferError> {
        Err(InferError::Unsupported {
            feature: "stage rewind".into(),
            detail: "this stage rebuilds from position 0".into(),
        })
    }
    /// Synchronize before the lease releases its hardware guard.
    fn drain(&self) -> Result<(), InferError>;
}

/// One `[1, seq, width]` tensor named `name`, as a v2 frame.
pub fn encode_hidden(name: &str, hidden: Tensor<3>, limit: usize) -> Result<Vec<u8>, InferError> {
    let [batch, seq, width] = hidden.dims();
    if batch != 1 || seq == 0 || width == 0 {
        return Err(InferError::InvalidRequest("hidden wire budget or shape".into()));
    }
    encode_tensors(&[NamedTensor::of(name, hidden)?], limit)
}

/// The single `[1, seq, width]` tensor named `name` of a v2 frame, in the
/// activation dtype of `format`; values not exact in it are refused.
pub fn decode_hidden(
    bytes: &[u8],
    name: &str,
    width: usize,
    max_seq: usize,
    format: WeightFormat,
    device: &Device,
) -> Result<Tensor<3>, InferError> {
    let limits = WireLimits { names: &[name], max_tensors: 1, max_bytes: bytes.len() };
    let tensor = decode_tensors(bytes, limits)?.pop().expect("one tensor");
    if !matches!(tensor.shape.as_slice(), &[1, seq, w] if seq <= max_seq && w == width) {
        return Err(InferError::InvalidRequest("hidden wire dimensions or length".into()));
    }
    if tensor.values.iter().any(|&value| match format {
        WeightFormat::F32 => false,
        WeightFormat::Bf16 => half::bf16::from_f32(value).to_f32() != value,
        _ => half::f16::from_f32(value).to_f32() != value,
    }) {
        return Err(InferError::InvalidRequest(
            "hidden values are not exact in the declared activation dtype".into(),
        ));
    }
    Ok(tensor.tensor::<3>(device)?.cast(format.activation_dtype()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_wire_refuses_overflow_nonfinite_and_dtype_changes() {
        let device = Device::flex();
        // 5 header + 2 + 6 name + 24 shape + 96 values.
        let mut bytes = encode_hidden(HIDDEN, Tensor::ones([1, 3, 8], &device), 133).unwrap();
        assert_eq!(bytes.len(), 133);
        let decoded = decode_hidden(&bytes, HIDDEN, 8, 16, WeightFormat::F32, &device).unwrap();
        assert_eq!(decoded.dims(), [1, 3, 8]);
        assert!(encode_hidden(HIDDEN, Tensor::ones([1, 3, 8], &device), 132).is_err());
        assert!(decode_hidden(&bytes, HIDDEN, 4, 16, WeightFormat::F32, &device).is_err());
        assert!(decode_hidden(&bytes, HIDDEN, 8, 2, WeightFormat::F32, &device).is_err());
        assert!(decode_hidden(&bytes, SCORES, 8, 16, WeightFormat::F32, &device).is_err());
        let values = 5 + 2 + 6 + 24;
        bytes[values..values + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(decode_hidden(&bytes, HIDDEN, 8, 16, WeightFormat::F32, &device).is_err());
        bytes[values..values + 4].copy_from_slice(&0.1234567f32.to_le_bytes());
        assert!(decode_hidden(&bytes, HIDDEN, 8, 16, WeightFormat::F16, &device).is_err());
        bytes[5 + 2 + 6..5 + 2 + 6 + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(decode_hidden(&bytes, HIDDEN, 8, usize::MAX, WeightFormat::F32, &device).is_err());
    }

    #[test]
    fn a_named_list_round_trips_exactly_and_refuses_what_it_does_not_expect() {
        let list = vec![
            NamedTensor { name: "hidden".into(), shape: vec![2, 3], values: vec![1.0, -2.5, 3e-30, 4.0, 5.0, f32::MAX] },
            NamedTensor { name: "saved".into(), shape: vec![1], values: vec![0.1] },
            NamedTensor { name: "saved".into(), shape: vec![2, 1, 1], values: vec![7.0, -0.0] },
        ];
        let bytes = encode_tensors(&list, 1 << 10).unwrap();
        let limits = WireLimits { names: &["hidden", "saved"], max_tensors: 3, max_bytes: 1 << 10 };
        let back = decode_tensors(&bytes, limits).unwrap();
        assert_eq!(back, list);
        assert_eq!(back[2].values[1].to_bits(), (-0.0f32).to_bits(), "bits, not values");

        assert!(decode_tensors(&bytes, WireLimits { names: &["hidden"], ..limits }).is_err(), "unknown name");
        assert!(decode_tensors(&bytes, WireLimits { max_tensors: 2, ..limits }).is_err());
        assert!(decode_tensors(&bytes, WireLimits { max_bytes: bytes.len() - 1, ..limits }).is_err());
        assert!(decode_tensors(&bytes[..bytes.len() - 1], limits).is_err(), "truncated");
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(decode_tensors(&longer, limits).is_err(), "trailing");
        let mut v1 = bytes.clone();
        v1[0] = 1;
        assert!(decode_tensors(&v1, limits).is_err(), "version");

        let mut bad = list.clone();
        bad[1].values[0] = f32::INFINITY;
        assert!(encode_tensors(&bad, 1 << 10).is_err());
        let mut bad = list.clone();
        bad[0].shape = vec![2, 0, 3];
        assert!(encode_tensors(&bad, 1 << 10).is_err());
        let mut bad = list;
        bad[0].shape = vec![1, 1, 1, 1, 6];
        assert!(encode_tensors(&bad, 1 << 10).is_err(), "rank five");
    }
}

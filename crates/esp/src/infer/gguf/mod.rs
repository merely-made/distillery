// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A strict GGUF reader: header, metadata, tensor table, tensor data decoded
//! to `f32`. An import format at the edge; nothing here executes.
//!
//! Every length read from the file is bounded by the size of the file before
//! anything is allocated, and a tensor type outside [`TensorType`] is refused
//! by name. The design follows the reader in eidola-ai/qwen3-burn (MIT OR
//! Apache-2.0); the block layouts are those of llama.cpp (MIT). The code is
//! this crate's own.

mod blocks;
mod convert;

pub use convert::convert_to_directory;

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

use crate::infer::InferError;

const MAGIC: [u8; 4] = *b"GGUF";
/// More metadata entries or tensors than any model carries.
const MAX_ENTRIES: u64 = 1 << 20;
const MAX_DIMS: u32 = 4;
const MAX_NESTING: u8 = 2;

fn bad(detail: impl Into<String>) -> InferError {
    InferError::InvalidWeights(format!("gguf: {}", detail.into()))
}

/// A metadata value, with the integer and float widths folded together.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::Unsigned(v) => Some(v),
            Value::Signed(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::Float(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(v) => Some(v),
            _ => None,
        }
    }
}

/// The tensor encodings this reader decodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorType {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
}

impl TensorType {
    fn from_id(id: u32, tensor: &str) -> Result<Self, InferError> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            30 => Self::Bf16,
            other => {
                return Err(InferError::Unsupported {
                    feature: format!("gguf tensor type {other}"),
                    detail: format!("tensor {tensor}"),
                });
            }
        })
    }

    /// `(values, bytes)` of one block.
    pub fn block(self) -> (u64, u64) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
        }
    }

    /// The name llama.cpp gives the type.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
        }
    }
}

/// One row of the tensor table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    /// Dimensions in GGUF order: the reverse of the PyTorch shape.
    pub dims: Vec<u64>,
    pub kind: TensorType,
    /// Bytes from the start of the file.
    pub offset: u64,
    pub values: u64,
    pub bytes: u64,
}

/// A parsed GGUF file over its source.
pub struct Gguf<R> {
    source: R,
    version: u32,
    metadata: BTreeMap<String, Value>,
    tensors: BTreeMap<String, TensorInfo>,
}

struct Cursor<'a, R> {
    source: &'a mut R,
    /// The length of the file: no count read from it may exceed this.
    length: u64,
}

impl<R: Read> Cursor<'_, R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], InferError> {
        let mut buffer = [0u8; N];
        self.source
            .read_exact(&mut buffer)
            .map_err(|error| bad(format!("truncated: {error}")))?;
        Ok(buffer)
    }
    fn u32(&mut self) -> Result<u32, InferError> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> Result<u64, InferError> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    /// A count of things at least `each` bytes long, which the file must hold.
    fn count(&mut self, each: u64) -> Result<usize, InferError> {
        let count = self.u64()?;
        if count
            .checked_mul(each)
            .is_none_or(|total| total > self.length)
        {
            return Err(bad(format!("a count of {count} exceeds the file")));
        }
        Ok(count as usize)
    }
    fn string(&mut self) -> Result<String, InferError> {
        let length = self.count(1)?;
        let mut buffer = vec![0u8; length];
        self.source
            .read_exact(&mut buffer)
            .map_err(|error| bad(format!("truncated string: {error}")))?;
        String::from_utf8(buffer).map_err(|_| bad("a string is not UTF-8"))
    }
    fn value(&mut self, kind: u32, depth: u8) -> Result<Value, InferError> {
        Ok(match kind {
            0 => Value::Unsigned(u64::from(self.bytes::<1>()?[0])),
            1 => Value::Signed(i64::from(i8::from_le_bytes(self.bytes()?))),
            2 => Value::Unsigned(u64::from(u16::from_le_bytes(self.bytes()?))),
            3 => Value::Signed(i64::from(i16::from_le_bytes(self.bytes()?))),
            4 => Value::Unsigned(u64::from(self.u32()?)),
            5 => Value::Signed(i64::from(i32::from_le_bytes(self.bytes()?))),
            6 => Value::Float(f64::from(f32::from_le_bytes(self.bytes()?))),
            7 => match self.bytes::<1>()?[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                other => return Err(bad(format!("a bool holds {other}"))),
            },
            8 => Value::String(self.string()?),
            9 => {
                if depth == MAX_NESTING {
                    return Err(bad("arrays nest too deeply"));
                }
                let element = self.u32()?;
                // Strings and arrays carry at least a u64; the rest one byte.
                let count = self.count(if matches!(element, 8 | 9) { 8 } else { 1 })?;
                let mut values = Vec::with_capacity(count);
                for _ in 0..count {
                    values.push(self.value(element, depth + 1)?);
                }
                Value::Array(values)
            }
            10 => Value::Unsigned(self.u64()?),
            11 => Value::Signed(i64::from_le_bytes(self.bytes()?)),
            12 => Value::Float(f64::from_le_bytes(self.bytes()?)),
            other => return Err(bad(format!("unknown metadata type {other}"))),
        })
    }
}

impl<R: Read + Seek> Gguf<R> {
    /// Read the header, metadata and tensor table, and check that the bytes
    /// of every tensor lie inside the file.
    pub fn open(mut source: R) -> Result<Self, InferError> {
        let io = |error: std::io::Error| bad(error.to_string());
        let length = source.seek(SeekFrom::End(0)).map_err(io)?;
        source.seek(SeekFrom::Start(0)).map_err(io)?;
        let mut cursor = Cursor {
            source: &mut source,
            length,
        };
        if cursor.bytes::<4>()? != MAGIC {
            return Err(bad("not a GGUF file"));
        }
        let version = cursor.u32()?;
        if !(2..=3).contains(&version) {
            return Err(InferError::Unsupported {
                feature: format!("gguf version {version}"),
                detail: "versions 2 and 3 are read".into(),
            });
        }
        let tensor_count = cursor.u64()?;
        let entry_count = cursor.u64()?;
        if tensor_count > MAX_ENTRIES || entry_count > MAX_ENTRIES {
            return Err(bad(
                "more tensors or metadata entries than a model carries",
            ));
        }

        let mut metadata = BTreeMap::new();
        for _ in 0..entry_count {
            let key = cursor.string()?;
            let kind = cursor.u32()?;
            let value = cursor.value(kind, 0)?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(bad(format!("metadata key {key} appears twice")));
            }
        }

        let mut rows = Vec::new();
        for _ in 0..tensor_count {
            let name = cursor.string()?;
            let rank = cursor.u32()?;
            if rank > MAX_DIMS {
                return Err(bad(format!("tensor {name} has {rank} dimensions")));
            }
            let mut dims = Vec::with_capacity(rank as usize);
            for _ in 0..rank {
                dims.push(cursor.u64()?);
            }
            let kind = TensorType::from_id(cursor.u32()?, &name)?;
            let offset = cursor.u64()?;
            rows.push((name, dims, kind, offset));
        }

        let alignment = match metadata.get("general.alignment") {
            None => 32,
            Some(value) => value
                .as_u64()
                .filter(|a| a.is_power_of_two())
                .ok_or_else(|| bad("general.alignment is not a power of two"))?,
        };
        let table_end = source.stream_position().map_err(io)?;
        let data_start = table_end
            .checked_next_multiple_of(alignment)
            .filter(|start| *start <= length)
            .ok_or_else(|| bad("the tensor data starts past the end of the file"))?;

        let mut tensors = BTreeMap::new();
        for (name, dims, kind, relative) in rows {
            let (block_values, block_bytes) = kind.block();
            let values = dims
                .iter()
                .try_fold(1u64, |total, &d| total.checked_mul(d))
                .filter(|values| values % block_values == 0)
                .ok_or_else(|| bad(format!("tensor {name}: size is not whole blocks")))?;
            let bytes = (values / block_values)
                .checked_mul(block_bytes)
                .ok_or_else(|| bad(format!("tensor {name}: size overflows")))?;
            let offset = data_start
                .checked_add(relative)
                .filter(|offset| {
                    relative % alignment == 0
                        && offset.checked_add(bytes).is_some_and(|end| end <= length)
                })
                .ok_or_else(|| {
                    bad(format!(
                        "tensor {name}: data lies outside the file or is misaligned"
                    ))
                })?;
            let info = TensorInfo {
                dims,
                kind,
                offset,
                values,
                bytes,
            };
            if tensors.insert(name.clone(), info).is_some() {
                return Err(bad(format!("tensor {name} appears twice")));
            }
        }
        Ok(Self {
            source,
            version,
            metadata,
            tensors,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }
    pub fn metadata(&self) -> &BTreeMap<String, Value> {
        &self.metadata
    }
    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    /// The values of a tensor as `f32`, in the element order of the file.
    /// Refuses a tensor larger than `limit` bytes as stored.
    pub fn read_f32(&mut self, name: &str, limit: u64) -> Result<Vec<f32>, InferError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("no tensor {name}")))?;
        if info.bytes > limit {
            return Err(bad(format!(
                "tensor {name} is {} bytes, over the limit of {limit}",
                info.bytes
            )));
        }
        let mut raw = vec![0u8; info.bytes as usize];
        self.source
            .seek(SeekFrom::Start(info.offset))
            .and_then(|_| self.source.read_exact(&mut raw))
            .map_err(|error| bad(format!("tensor {name}: {error}")))?;
        Ok(blocks::decode(info.kind, &raw))
    }
}

#[cfg(test)]
mod tests;

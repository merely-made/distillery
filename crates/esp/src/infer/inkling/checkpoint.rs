// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The checkpoint file: its header checked against the table the config
//! implies, then exact byte ranges read on request. The 19.5 GB file is never
//! read whole; one expert is one seek per tensor.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use safetensors::tensor::{Dtype, Metadata, TensorInfo};

use super::names::{ExpertFormat, FloatType, TEXT, expected};
use super::{InklingConfig, bad_weights, quant};
use crate::infer::InferError;

const HEADER_LIMIT: u64 = 16 * 1024 * 1024;
const INDEX: &str = "model.safetensors.index.json";

/// One expert's weights as `f32`, row-major.
#[derive(Debug)]
pub struct Expert {
    /// `[2 * intermediate, hidden]`: every gate row, then every up row.
    pub gate_up: Vec<f32>,
    /// `[hidden, intermediate]`.
    pub down: Vec<f32>,
}

/// An expert tensor as stored: NVFP4 codes (two a byte, even element low) with
/// one e4m3 scale per 16 values and the expert's factor, or MXFP8 e4m3 bytes
/// with one power-of-two scale byte per 32 values. Rows are contiguous.
#[derive(Debug)]
pub struct StoredMatrix {
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub factor: Option<f32>,
}

pub struct Checkpoint {
    file: File,
    data_start: u64,
    tensors: BTreeMap<String, TensorInfo>,
    formats: Vec<ExpertFormat>,
    config: InklingConfig,
    bytes_read: u64,
    directory: PathBuf,
}

fn floats(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>, InferError> {
    let values: Vec<f32> = match dtype {
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::BF16 => bytes
            .chunks_exact(2)
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        other => return Err(bad_weights(format!("{other:?} is not a float tensor"))),
    };
    Ok(values)
}

fn finite(name: &str, values: Vec<f32>) -> Result<Vec<f32>, InferError> {
    if values.iter().all(|v| v.is_finite()) {
        return Ok(values);
    }
    Err(bad_weights(format!("non-finite value in {name}")))
}

impl Checkpoint {
    /// The path of the single weight file `directory`'s index names.
    ///
    /// # Errors
    /// When the index is unreadable, names no file or several, or names one
    /// outside the directory.
    pub fn weights_path(directory: &Path) -> Result<PathBuf, InferError> {
        #[derive(serde::Deserialize)]
        struct Index {
            weight_map: BTreeMap<String, String>,
        }
        let index = std::fs::read(directory.join(INDEX)).map_err(bad_weights)?;
        let index: Index = serde_json::from_slice(&index).map_err(bad_weights)?;
        let mut files: Vec<&String> = index.weight_map.values().collect();
        files.dedup();
        let [name] = files[..] else {
            return Err(bad_weights("the weight index must name exactly one file"));
        };
        if name.contains(['/', '\\', ':']) || !name.ends_with(".safetensors") {
            return Err(bad_weights(format!("invalid weight file name {name:?}")));
        }
        Ok(directory.join(name))
    }

    /// Open the single weight file `directory`'s index names and check its
    /// tensors, by name, type and shape, against what `config` implies.
    pub fn open(directory: &Path, config: &InklingConfig) -> Result<Self, InferError> {
        #[derive(serde::Deserialize)]
        struct Index {
            weight_map: BTreeMap<String, String>,
        }
        let index = std::fs::read(directory.join(INDEX)).map_err(bad_weights)?;
        let index: Index = serde_json::from_slice(&index).map_err(bad_weights)?;
        let path = Self::weights_path(directory)?;

        let mut file = File::open(path).map_err(bad_weights)?;
        let length = file.metadata().map_err(bad_weights)?.len();
        let mut prefix = [0u8; 8];
        file.read_exact(&mut prefix).map_err(bad_weights)?;
        let header_length = u64::from_le_bytes(prefix);
        if header_length > HEADER_LIMIT || header_length.checked_add(8).is_none_or(|n| n > length) {
            return Err(bad_weights("invalid safetensors header length"));
        }
        let mut header = vec![0; header_length as usize];
        file.read_exact(&mut header).map_err(bad_weights)?;
        let metadata: Metadata = serde_json::from_slice(&header).map_err(bad_weights)?;
        let mut infos: Vec<(String, TensorInfo)> =
            metadata.tensors().into_iter().map(|(name, info)| (name, info.clone())).collect();
        infos.sort_by_key(|(_, info)| info.data_offsets);
        // The data is one gapless run of the tensors, each its declared size.
        let mut next = 0usize;
        for (name, info) in &infos {
            let bytes = info
                .shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .and_then(|n| n.checked_mul(info.dtype.bitsize()))
                .map(|bits| bits.div_ceil(8));
            if info.data_offsets.0 != next || bytes != info.data_offsets.1.checked_sub(next) {
                return Err(bad_weights(format!("invalid tensor offsets: {name}")));
            }
            next = info.data_offsets.1;
        }
        if next as u64 != length - 8 - header_length {
            return Err(bad_weights("data size disagrees with the header"));
        }
        let tensors: BTreeMap<String, TensorInfo> = infos.into_iter().collect();
        if tensors.len() != index.weight_map.len() || tensors.keys().any(|k| !index.weight_map.contains_key(k)) {
            return Err(bad_weights("the weight index and the file name different tensors"));
        }

        let formats = (0..config.text_config.num_hidden_layers)
            .map(|layer| {
                let name = format!("{TEXT}layers.{layer}.mlp.experts.w13_weight");
                let info = tensors.get(&name).ok_or_else(|| bad_weights(format!("missing tensor {name}")))?;
                ExpertFormat::of(info.dtype)
                    .ok_or_else(|| bad_weights(format!("{name} is stored as {:?}", info.dtype)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let table = expected(config, &formats);
        if let Some(name) = tensors.keys().find(|name| !table.contains_key(*name)) {
            return Err(bad_weights(format!("unexpected tensor {name}")));
        }
        for (name, (dtype, shape)) in &table {
            let info = tensors.get(name).ok_or_else(|| bad_weights(format!("missing tensor {name}")))?;
            if info.dtype != *dtype || info.shape != *shape {
                return Err(bad_weights(format!(
                    "{name} is {:?} {:?}, expected {dtype:?} {shape:?}",
                    info.dtype, info.shape
                )));
            }
        }
        Ok(Self {
            file,
            data_start: 8 + header_length,
            tensors,
            formats,
            config: config.clone(),
            bytes_read: 8 + header_length,
            directory: directory.to_path_buf(),
        })
    }

    pub fn config(&self) -> &InklingConfig {
        &self.config
    }

    /// The directory the checkpoint was opened from.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Every tensor name with its element type and shape.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, Dtype, &[usize])> {
        self.tensors.iter().map(|(name, info)| (name.as_str(), info.dtype, info.shape.as_slice()))
    }

    /// The shape of a tensor, by its name in the file.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>, InferError> {
        Ok(self.info(name)?.shape.clone())
    }

    pub fn expert_format(&self, layer: usize) -> Option<ExpertFormat> {
        self.formats.get(layer).copied()
    }

    /// Bytes requested from the file, the header included.
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    fn info(&self, name: &str) -> Result<&TensorInfo, InferError> {
        self.tensors.get(name).ok_or_else(|| bad_weights(format!("no tensor {name}")))
    }

    /// `count` items of `size` bytes from item `first` of a tensor.
    fn read(&mut self, name: &str, first: usize, count: usize, size: usize) -> Result<Vec<u8>, InferError> {
        let info = self.info(name)?;
        let (start, end) = info.data_offsets;
        let range = first
            .checked_mul(size)
            .and_then(|from| Some((from, from.checked_add(count.checked_mul(size)?)?)))
            .filter(|&(_, to)| to <= end - start)
            .ok_or_else(|| bad_weights(format!("range outside {name}")))?;
        let at = self.data_start + (start + range.0) as u64;
        self.file.seek(SeekFrom::Start(at)).map_err(bad_weights)?;
        let mut bytes = vec![0; range.1 - range.0];
        self.file.read_exact(&mut bytes).map_err(bad_weights)?;
        self.bytes_read += bytes.len() as u64;
        Ok(bytes)
    }

    /// A whole bf16 or f32 tensor, by its name in the file, of at most
    /// `limit` bytes as stored.
    pub fn read_f32(&mut self, name: &str, limit: usize) -> Result<Vec<f32>, InferError> {
        let info = self.info(name)?;
        let (dtype, bytes) = (info.dtype, info.data_offsets.1 - info.data_offsets.0);
        if bytes > limit {
            return Err(bad_weights(format!("{name} is {bytes} bytes, over the limit of {limit}")));
        }
        let raw = self.read(name, 0, bytes, 1)?;
        finite(name, floats(dtype, &raw)?)
    }

    /// Rows `first..first + count` of a two-dimensional float tensor, such as
    /// the output embedding without its padding rows.
    pub fn read_rows_f32(&mut self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, InferError> {
        let info = self.info(name)?;
        let [_, columns] = info.shape[..] else {
            return Err(bad_weights(format!("{name} is not a matrix")));
        };
        let dtype = info.dtype;
        let raw = self.read(name, first, count, columns * dtype.bitsize() / 8)?;
        finite(name, floats(dtype, &raw)?)
    }

    /// Rows `first..first + count` of a bf16 matrix, as stored.
    pub fn read_bf16_rows(&mut self, name: &str, first: usize, count: usize) -> Result<Vec<half::bf16>, InferError> {
        let info = self.info(name)?;
        let ([_, columns], Dtype::BF16) = (&info.shape[..], info.dtype) else {
            return Err(bad_weights(format!("{name} is not a bf16 matrix")));
        };
        let raw = self.read(name, first, count, columns * 2)?;
        let rows: Vec<half::bf16> = raw.as_chunks::<2>().0.iter().map(|b| half::bf16::from_le_bytes(*b)).collect();
        if rows.iter().any(|v| !v.is_finite()) {
            return Err(bad_weights(format!("non-finite value in {name}")));
        }
        Ok(rows)
    }

    /// One expert of one layer, decoded.
    pub fn expert(&mut self, layer: usize, expert: usize) -> Result<Expert, InferError> {
        let t = &self.config.text_config;
        let (experts, h, i) = (t.n_routed_experts, t.hidden_size, t.intermediate_size);
        let format = self
            .expert_format(layer)
            .filter(|_| expert < experts)
            .ok_or_else(|| bad_weights(format!("no expert {expert} in layer {layer}")))?;
        let stored = self.matrix(layer, expert, "w13_weight", format, 2 * i, h)?;
        Ok(Expert {
            gate_up: quant::gate_rows_then_up_rows(&stored, 2 * i, h),
            down: self.matrix(layer, expert, "w2_weight", format, h, i)?,
        })
    }

    /// One expert's tensor (`w13_weight` or `w2_weight`) as stored, not decoded:
    /// NVFP4 or MXFP8 only.
    pub fn stored_matrix(&mut self, layer: usize, expert: usize, tensor: &str) -> Result<StoredMatrix, InferError> {
        let t = &self.config.text_config;
        let (h, i) = (t.hidden_size, t.intermediate_size);
        let values = match tensor {
            "w13_weight" => 2 * i * h,
            "w2_weight" => h * i,
            _ => return Err(bad_weights(format!("no expert tensor {tensor}"))),
        };
        let name = format!("{TEXT}layers.{layer}.mlp.experts.{tensor}");
        match self.expert_format(layer) {
            Some(ExpertFormat::Nvfp4) => {
                let codes = self.read(&name, expert, 1, values / 2)?;
                let scales = self.read(&format!("{name}_scale"), expert, 1, values / quant::NVFP4_BLOCK)?;
                let amax = floats(Dtype::F32, &self.read(&format!("{name}_amax"), expert, 1, 4)?)?[0];
                let denominator =
                    floats(Dtype::F32, &self.read(&format!("{name}_outer_scale_denominator"), 0, 1, 4)?)?[0];
                Ok(StoredMatrix { codes, scales, factor: Some(amax / denominator) })
            }
            Some(ExpertFormat::Mxfp8) => {
                let codes = self.read(&name, expert, 1, values)?;
                let scales = self.read(&format!("{name}_scale"), expert, 1, values / quant::MXFP8_BLOCK)?;
                Ok(StoredMatrix { codes, scales, factor: None })
            }
            _ => Err(bad_weights(format!("layer {layer} does not store experts as NVFP4 or MXFP8"))),
        }
    }

    fn matrix(
        &mut self,
        layer: usize,
        expert: usize,
        tensor: &str,
        format: ExpertFormat,
        rows: usize,
        columns: usize,
    ) -> Result<Vec<f32>, InferError> {
        let name = format!("{TEXT}layers.{layer}.mlp.experts.{tensor}");
        let values = rows * columns;
        let decoded = match format {
            ExpertFormat::Nvfp4 => {
                let codes = self.read(&name, expert, 1, values / 2)?;
                let scales = self.read(&format!("{name}_scale"), expert, 1, values / quant::NVFP4_BLOCK)?;
                let amax = floats(Dtype::F32, &self.read(&format!("{name}_amax"), expert, 1, 4)?)?[0];
                let denominator =
                    floats(Dtype::F32, &self.read(&format!("{name}_outer_scale_denominator"), 0, 1, 4)?)?[0];
                quant::nvfp4(&codes, &scales, amax / denominator)
            }
            ExpertFormat::Mxfp8 => {
                let stored = self.read(&name, expert, 1, values)?;
                let scales = self.read(&format!("{name}_scale"), expert, 1, values / quant::MXFP8_BLOCK)?;
                quant::mxfp8(&stored, &scales)
            }
            ExpertFormat::Float(kind) => {
                let (dtype, size) = match kind {
                    FloatType::F32 => (Dtype::F32, 4),
                    FloatType::Bf16 => (Dtype::BF16, 2),
                };
                floats(dtype, &self.read(&name, expert, 1, values * size)?)?
            }
        };
        finite(&format!("{name} expert {expert}"), decoded)
    }
}

#[cfg(test)]
mod tests;

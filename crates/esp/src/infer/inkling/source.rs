// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Where a checkpoint's tensor bytes come from: a safetensors file on disk, or
//! the layer library's pieces (`library_source`). The checkpoint and the head
//! file keep their tensor tables; a source only hands back bytes as stored.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

use safetensors::tensor::{Metadata, TensorInfo};

use super::bad_weights;
use crate::infer::InferError;

const HEADER_LIMIT: u64 = 16 * 1024 * 1024;

pub(super) type Tensors = BTreeMap<String, TensorInfo>;

/// Bytes of named tensors, as stored.
pub(super) trait TensorSource: Send {
    /// Fill `out` with bytes `range` of tensor `name`, whose table entry is
    /// `info`; `range` counts from the tensor's first byte.
    fn read_into(&mut self, name: &str, info: &TensorInfo, range: Range<usize>, out: &mut [u8])
    -> Result<(), InferError>;

    /// The head file's source and table, or an error when there is none.
    fn draft(&mut self) -> Result<(Box<dyn TensorSource>, Tensors), InferError>;
}

/// A safetensors file, read by seeking.
pub(super) struct FileSource {
    file: File,
    data_start: u64,
    /// The directory the head file is looked for in.
    directory: Option<std::path::PathBuf>,
    draft_name: &'static str,
}

impl FileSource {
    /// The length prefix and header, before the first tensor.
    pub(super) fn header_bytes(&self) -> u64 {
        self.data_start
    }
}

impl TensorSource for FileSource {
    fn read_into(
        &mut self,
        _name: &str,
        info: &TensorInfo,
        range: Range<usize>,
        out: &mut [u8],
    ) -> Result<(), InferError> {
        let at = self.data_start + (info.data_offsets.0 + range.start) as u64;
        self.file.seek(SeekFrom::Start(at)).map_err(bad_weights)?;
        self.file.read_exact(out).map_err(bad_weights)
    }

    fn draft(&mut self) -> Result<(Box<dyn TensorSource>, Tensors), InferError> {
        let directory = self.directory.as_ref().ok_or_else(|| bad_weights("this file has no head file beside it"))?;
        let (source, tensors) = open_safetensors(&directory.join(self.draft_name), None, self.draft_name)?;
        Ok((Box::new(source), tensors))
    }
}

/// Open a safetensors file and check that its data is one gapless run of its
/// tensors, each its declared size. `directory` is where a head file is
/// looked for later; `label` names the file in errors.
pub(super) fn open_safetensors(
    path: &Path,
    directory: Option<&Path>,
    label: &'static str,
) -> Result<(FileSource, Tensors), InferError> {
    let mut file = File::open(path).map_err(|error| bad_weights(format!("{}: {error}", path.display())))?;
    let length = file.metadata().map_err(bad_weights)?.len();
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).map_err(bad_weights)?;
    let header_length = u64::from_le_bytes(prefix);
    if header_length > HEADER_LIMIT || header_length.checked_add(8).is_none_or(|n| n > length) {
        return Err(bad_weights(format!("{label}: invalid header length")));
    }
    let mut header = vec![0; header_length as usize];
    file.read_exact(&mut header).map_err(bad_weights)?;
    let tensors = gapless(&header, length - 8 - header_length, label)?;
    let source = FileSource {
        file,
        data_start: 8 + header_length,
        directory: directory.map(Path::to_path_buf),
        draft_name: super::draft_file::FILE,
    };
    Ok((source, tensors))
}

/// The table of a safetensors header whose data takes `data_bytes`, refused
/// unless the tensors fill the data exactly, in order, without gaps.
pub(super) fn gapless(header: &[u8], data_bytes: u64, label: &str) -> Result<Tensors, InferError> {
    let metadata: Metadata = serde_json::from_slice(header).map_err(bad_weights)?;
    let mut infos: Vec<(String, TensorInfo)> =
        metadata.tensors().into_iter().map(|(name, info)| (name, info.clone())).collect();
    infos.sort_by_key(|(_, info)| info.data_offsets);
    let mut next = 0usize;
    for (name, info) in &infos {
        let bytes = info
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .and_then(|n| n.checked_mul(info.dtype.bitsize()))
            .map(|bits| bits.div_ceil(8));
        if info.data_offsets.0 != next || bytes != info.data_offsets.1.checked_sub(next) {
            return Err(bad_weights(format!("{label}: invalid tensor offsets: {name}")));
        }
        next = info.data_offsets.1;
    }
    if next as u64 != data_bytes {
        return Err(bad_weights(format!("{label}: data size disagrees with the header")));
    }
    Ok(infos.into_iter().collect())
}

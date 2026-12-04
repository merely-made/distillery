// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Tensor bytes served from library pieces. A piece is fetched whole (the
//! store reads blobs whole), checked against its content id and its tensors
//! against the checkpoint's table, and kept until another piece is asked
//! for. Each layer's NVFP4 denominator is kept once its layer piece is read,
//! so an expert read does not fetch the layer piece again.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use eidetic::ManifestId;
use safetensors::tensor::TensorInfo;

use super::bad_weights;
use super::library::InklingPieces;
use super::pieces::{Home, Piece, home};
use super::source::{TensorSource, Tensors, gapless};
use crate::infer::InferError;
use crate::infer::layer_library::LayerArtifact;

/// Fetches a piece's bytes, for example with [`LayerArtifact::read`] on a
/// store the caller holds.
pub type PieceFetch = Box<dyn FnMut(&LayerArtifact) -> Result<Vec<u8>, InferError> + Send>;

struct Held {
    piece: Piece,
    bytes: Vec<u8>,
    data_start: usize,
    tensors: Tensors,
}

pub(super) struct LibrarySource {
    pieces: Arc<InklingPieces>,
    fetch: Arc<Mutex<PieceFetch>>,
    experts: usize,
    /// Serve every name from this piece (the head file), else route by name.
    only: Option<Piece>,
    held: Option<Held>,
    kept: HashMap<String, Vec<u8>>,
    draft_table: Tensors,
}

impl LibrarySource {
    pub(super) fn new(pieces: Arc<InklingPieces>, fetch: PieceFetch, experts: usize, draft_table: Tensors) -> Self {
        let fetch = Arc::new(Mutex::new(fetch));
        Self { pieces, fetch, experts, only: None, held: None, kept: HashMap::new(), draft_table }
    }

    fn load(&mut self, piece: Piece) -> Result<&Held, InferError> {
        if self.held.as_ref().is_none_or(|held| held.piece != piece) {
            self.held = None;
            let artifact = self.pieces.get(piece).ok_or_else(|| bad_weights(format!("no {piece:?} in the library")))?;
            let bytes = (self.fetch.lock().map_err(|_| bad_weights("the piece fetch lock was poisoned"))?)(artifact)?;
            if bytes.len() as u64 != artifact.byte_size || ManifestId::of_blob(&bytes) != artifact.blob {
                return Err(bad_weights(format!("{piece:?} does not match its library reference")));
            }
            let prefix: [u8; 8] = bytes.get(..8).and_then(|b| b.try_into().ok()).ok_or_else(|| bad_weights("short piece"))?;
            let header = u64::from_le_bytes(prefix) as usize;
            let data_start = header.checked_add(8).filter(|&n| n <= bytes.len()).ok_or_else(|| bad_weights("bad piece header"))?;
            let label = format!("{piece:?}");
            let tensors = gapless(&bytes[8..data_start], (bytes.len() - data_start) as u64, &label)?;
            if matches!(piece, Piece::Layer(_)) {
                for (name, info) in tensors.iter().filter(|(name, _)| name.ends_with("_outer_scale_denominator")) {
                    let at = data_start + info.data_offsets.0..data_start + info.data_offsets.1;
                    self.kept.insert(name.clone(), bytes[at].to_vec());
                }
            }
            self.held = Some(Held { piece, bytes, data_start, tensors });
        }
        Ok(self.held.as_ref().expect("held above"))
    }

    /// Copy bytes `range` of `name` in `piece`, whose shape there is `shape`.
    fn copy(&mut self, piece: Piece, name: &str, info: &TensorInfo, shape: &[usize], range: Range<usize>, out: &mut [u8])
    -> Result<(), InferError> {
        let held = self.load(piece)?;
        let entry = held.tensors.get(name).ok_or_else(|| bad_weights(format!("{piece:?} has no {name}")))?;
        if entry.dtype != info.dtype || entry.shape != shape || range.end > entry.data_offsets.1 - entry.data_offsets.0 {
            return Err(bad_weights(format!("{name} in {piece:?} is {:?} {:?}", entry.dtype, entry.shape)));
        }
        let at = held.data_start + entry.data_offsets.0;
        out.copy_from_slice(&held.bytes[at + range.start..at + range.end]);
        Ok(())
    }
}

impl TensorSource for LibrarySource {
    fn read_into(&mut self, name: &str, info: &TensorInfo, range: Range<usize>, out: &mut [u8])
    -> Result<(), InferError> {
        if let Some(kept) = self.kept.get(name) {
            out.copy_from_slice(kept.get(range).ok_or_else(|| bad_weights(format!("range outside {name}")))?);
            return Ok(());
        }
        let home = match self.only {
            Some(piece) => Home::Whole(piece),
            None => home(name).ok_or_else(|| bad_weights(format!("{name} has no library piece")))?,
        };
        match home {
            Home::Whole(piece) => self.copy(piece, name, info, &info.shape.clone(), range, out),
            Home::PerExpert(layer) => {
                // A range may span experts; each slice comes from its own piece.
                let slice = (info.data_offsets.1 - info.data_offsets.0) / self.experts;
                let mut shape = info.shape.clone();
                shape[0] = 1;
                let mut at = range.start;
                while at < range.end {
                    let expert = at / slice;
                    let end = range.end.min((expert + 1) * slice);
                    let local = at - expert * slice..end - expert * slice;
                    let into = &mut out[at - range.start..end - range.start];
                    self.copy(Piece::Expert(layer, expert), name, info, &shape, local, into)?;
                    at = end;
                }
                Ok(())
            }
        }
    }

    fn draft(&mut self) -> Result<(Box<dyn TensorSource>, Tensors), InferError> {
        if self.pieces.draft.is_none() || self.draft_table.is_empty() {
            return Err(bad_weights("the library row has no draft head"));
        }
        let source = Self {
            pieces: self.pieces.clone(),
            fetch: self.fetch.clone(),
            experts: self.experts,
            only: Some(Piece::Draft),
            held: None,
            kept: HashMap::new(),
            draft_table: Tensors::new(),
        };
        Ok((Box::new(source), self.draft_table.clone()))
    }
}

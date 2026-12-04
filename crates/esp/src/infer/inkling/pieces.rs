// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! How the checkpoint is cut into library pieces (inkling-body D60), worked
//! out from the tables alone. Each piece is a safetensors file of tensors as
//! the checkpoint stores them: a layer's own tensors and the queries that
//! feed it, each expert's slice of its layer's stacked tensors, and the
//! embedding, the final norm and head, the loop's message queries, the vision
//! tower and the draft head as their own pieces. Every stored byte lands in
//! exactly one piece, so nothing is requantized (D6).

use std::collections::BTreeMap;
use std::ops::Range;

use safetensors::tensor::{Dtype, Metadata, TensorInfo};
use serde::{Deserialize, Serialize};

use super::names::{TEXT, VISION};
use super::source::Tensors;
use super::{InklingConfig, bad_weights};
use crate::infer::InferError;

/// One piece of the library row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Piece {
    /// The input embedding and its norm.
    Embedding,
    /// The final norm, the output query and the output embedding.
    Head,
    /// The message queries of the looped layers.
    Loop,
    /// Every vision tensor.
    Vision,
    /// The prediction head's file.
    Draft,
    /// A layer's tensors but its experts, with its attention and MLP queries.
    Layer(usize),
    /// One expert of one layer.
    Expert(usize, usize),
}

/// Where a checkpoint tensor goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Home {
    Whole(Piece),
    /// One slice per expert of this layer.
    PerExpert(usize),
}

fn number(text: &str) -> Option<usize> {
    text.parse().ok()
}

/// The home of checkpoint tensor `name`; `None` for a name outside the plan.
pub(super) fn home(name: &str) -> Option<Home> {
    if name.starts_with(VISION) {
        return Some(Home::Whole(Piece::Vision));
    }
    let rest = name.strip_prefix(TEXT)?;
    let whole = |piece| Some(Home::Whole(piece));
    match rest {
        "embed.weight" | "embed_norm.weight" => return whole(Piece::Embedding),
        "norm.weight" | "unembed.weight" | "attn_res.output_query" => return whole(Piece::Head),
        "middle_cycle_cross_pass_queries" | "middle_cycle_cross_pass_kv_queries" => return whole(Piece::Loop),
        _ => (),
    }
    // Query `i` builds the attention input of layer `i + 1`.
    if let Some(query) = rest.strip_prefix("attn_res.attn_queries.") {
        return whole(Piece::Layer(number(query)? + 1));
    }
    if let Some(layer) = rest.strip_prefix("attn_res.mlp_queries.") {
        return whole(Piece::Layer(number(layer)?));
    }
    let (layer, tail) = rest.strip_prefix("layers.")?.split_once('.')?;
    let layer = number(layer)?;
    match tail.strip_prefix("mlp.experts.") {
        // The per-layer NVFP4 denominator stays with the layer.
        Some(tensor) if !tensor.ends_with("_outer_scale_denominator") => Some(Home::PerExpert(layer)),
        _ => whole(Piece::Layer(layer)),
    }
}

/// One tensor in a piece: as the piece names and shapes it, and the bytes of
/// the source tensor it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Entry {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub source: Range<usize>,
}

/// A piece's tensors in the order a safetensors writer puts them: widest
/// type first, then by name.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Layout {
    pub entries: Vec<Entry>,
}

impl Layout {
    fn sort(&mut self) {
        self.entries.sort_by(|a, b| b.dtype.cmp(&a.dtype).then_with(|| a.name.cmp(&b.name)));
    }

    /// The length prefix and padded header, as `safetensors::serialize`
    /// writes them for these tensors.
    pub(super) fn header(&self) -> Result<Vec<u8>, InferError> {
        let mut at = 0;
        let infos = self
            .entries
            .iter()
            .map(|entry| {
                let end = at + entry.source.len();
                let info = TensorInfo { dtype: entry.dtype, shape: entry.shape.clone(), data_offsets: (at, end) };
                at = end;
                (entry.name.clone(), info)
            })
            .collect();
        let metadata = Metadata::new(None, infos).map_err(bad_weights)?;
        let mut json = serde_json::to_vec(&metadata).map_err(bad_weights)?;
        json.resize(json.len().next_multiple_of(8), b' ');
        let mut header = (json.len() as u64).to_le_bytes().to_vec();
        header.extend(json);
        Ok(header)
    }

    pub(super) fn data_bytes(&self) -> u64 {
        self.entries.iter().map(|entry| entry.source.len() as u64).sum()
    }

    /// The whole piece's size, header included.
    pub(super) fn bytes(&self) -> Result<u64, InferError> {
        Ok(self.header()?.len() as u64 + self.data_bytes())
    }
}

fn tensor_bytes(info: &TensorInfo) -> usize {
    info.data_offsets.1 - info.data_offsets.0
}

/// Every piece's layout from the checkpoint's table and, when there is one,
/// the head file's. A tensor outside the plan is refused by name.
pub(super) fn layouts(
    config: &InklingConfig,
    checkpoint: &Tensors,
    draft: Option<&Tensors>,
) -> Result<BTreeMap<Piece, Layout>, InferError> {
    let experts = config.text_config.n_routed_experts;
    let mut plan: BTreeMap<Piece, Layout> = BTreeMap::new();
    for (name, info) in checkpoint {
        let size = tensor_bytes(info);
        match home(name).ok_or_else(|| bad_weights(format!("{name} has no library piece")))? {
            Home::Whole(piece) => plan.entry(piece).or_default().entries.push(Entry {
                name: name.clone(),
                dtype: info.dtype,
                shape: info.shape.clone(),
                source: 0..size,
            }),
            Home::PerExpert(layer) => {
                if info.shape.first() != Some(&experts) || size % experts != 0 {
                    return Err(bad_weights(format!("{name} is not stacked by expert")));
                }
                let slice = size / experts;
                let mut shape = info.shape.clone();
                shape[0] = 1;
                for expert in 0..experts {
                    plan.entry(Piece::Expert(layer, expert)).or_default().entries.push(Entry {
                        name: name.clone(),
                        dtype: info.dtype,
                        shape: shape.clone(),
                        source: expert * slice..(expert + 1) * slice,
                    });
                }
            }
        }
    }
    if let Some(draft) = draft {
        let layout = plan.entry(Piece::Draft).or_default();
        for (name, info) in draft {
            let source = 0..tensor_bytes(info);
            layout.entries.push(Entry { name: name.clone(), dtype: info.dtype, shape: info.shape.clone(), source });
        }
    }
    plan.values_mut().for_each(Layout::sort);
    Ok(plan)
}

/// What a device holding one stage needs from the library.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagePieces {
    pub layers: Range<usize>,
    /// Each piece and its size, header included.
    pub pieces: Vec<(Piece, u64)>,
    pub bytes: u64,
}

/// The pieces a device needs to run `layers` (cut only at the loop's edges,
/// D52), plus the vision tower when `vision`, plus the draft head when
/// `draft` (which reads the embedding and the head as well). `size` gives a
/// piece's bytes.
pub fn stage_pieces(
    config: &InklingConfig,
    layers: Range<usize>,
    vision: bool,
    draft: bool,
    size: impl Fn(Piece) -> Option<u64>,
) -> Result<StagePieces, InferError> {
    let text = &config.text_config;
    let total = text.num_hidden_layers;
    let (core_start, core_end) = (text.loop_config.core_start, text.loop_config.core_end);
    let edges = [0, core_start, core_end, total];
    if layers.is_empty() || !edges.contains(&layers.start) || !edges.contains(&layers.end) {
        return Err(InferError::InvalidRequest(format!(
            "inkling: layers {layers:?} do not start and end at {edges:?} (D52)"
        )));
    }
    let mut wanted = Vec::new();
    if layers.start == 0 || draft {
        wanted.push(Piece::Embedding);
    }
    if layers.end == total || draft {
        wanted.push(Piece::Head);
    }
    if layers.start < core_end && core_start < layers.end {
        wanted.push(Piece::Loop);
    }
    if vision {
        wanted.push(Piece::Vision);
    }
    if draft {
        wanted.push(Piece::Draft);
    }
    for layer in layers.clone() {
        wanted.push(Piece::Layer(layer));
        wanted.extend((0..text.n_routed_experts).map(|expert| Piece::Expert(layer, expert)));
    }
    let pieces = wanted
        .into_iter()
        .map(|piece| Ok((piece, size(piece).ok_or_else(|| bad_weights(format!("no {piece:?} in the library")))?)))
        .collect::<Result<Vec<_>, InferError>>()?;
    let bytes = pieces.iter().map(|(_, bytes)| bytes).sum();
    Ok(StagePieces { layers, pieces, bytes })
}

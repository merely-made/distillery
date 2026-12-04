// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The Inkling checkpoint as layer-library pieces (inkling-body D60): the
//! import, which streams each piece from the checkpoint file into one buffer
//! and saves it, then saves the piece list in the library (D72); a presence
//! check that reads no piece; a checkpoint that reads from the pieces; and a
//! byte-for-byte comparison of the two.
//!
//! The store reads and writes a blob whole, and saving copies it once more,
//! so the largest piece (the embedding or the head) is held twice while it
//! is saved and once while it is read.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use eidetic::typed::TypedPayload;
use eidetic::{ManifestId, SchemaRef};
use safetensors::tensor::{Dtype, TensorInfo};
use serde::{Deserialize, Serialize};

use super::library_source::{LibrarySource, PieceFetch};
use super::names::{ExpertFormat, TEXT, expected};
use super::pieces::{Home, Layout, Piece, home, layouts};
use super::source::Tensors;
use super::{Checkpoint, InklingConfig, bad_weights, draft_file};
use crate::infer::InferError;
use crate::infer::layer_library::LayerArtifact;

const SCHEMA: &[u8] = br#"{"format":"mere-native","schema_id":"esp.inkling-pieces/v1","body":{"version":1,"description":"The config and every piece of one imported Inkling checkpoint.","additional_properties":false}}"#;

/// Every piece of one imported checkpoint, and its config. The import saves
/// it in the library beside the pieces.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InklingPieces {
    /// The checkpoint's config, as [`InklingConfig`] reads it.
    pub config: serde_json::Value,
    pub embedding: LayerArtifact,
    pub head: LayerArtifact,
    pub loop_queries: LayerArtifact,
    pub vision: LayerArtifact,
    pub draft: Option<LayerArtifact>,
    pub layers: Vec<LayerArtifact>,
    /// `[layer][expert]`.
    pub experts: Vec<Vec<LayerArtifact>>,
    /// The stored type of each layer's `w13_weight`, which names its format.
    pub expert_types: Vec<Dtype>,
}

impl TypedPayload for InklingPieces {
    fn schema_ref() -> SchemaRef {
        SchemaRef::from_id(ManifestId::of_blob(SCHEMA))
    }
}

impl InklingPieces {
    /// # Errors
    /// When the stored config is not one [`InklingConfig`] accepts.
    pub fn parse_config(&self) -> Result<InklingConfig, InferError> {
        InklingConfig::from_json_bytes(&serde_json::to_vec(&self.config).map_err(bad_weights)?)
    }

    pub fn get(&self, piece: Piece) -> Option<&LayerArtifact> {
        match piece {
            Piece::Embedding => Some(&self.embedding),
            Piece::Head => Some(&self.head),
            Piece::Loop => Some(&self.loop_queries),
            Piece::Vision => Some(&self.vision),
            Piece::Draft => self.draft.as_ref(),
            Piece::Layer(layer) => self.layers.get(layer),
            Piece::Expert(layer, expert) => self.experts.get(layer)?.get(expert),
        }
    }

    /// Every piece, in order.
    pub fn all(&self) -> Vec<(Piece, &LayerArtifact)> {
        let mut all = vec![(Piece::Embedding, &self.embedding), (Piece::Head, &self.head)];
        all.push((Piece::Loop, &self.loop_queries));
        all.push((Piece::Vision, &self.vision));
        all.extend(self.draft.iter().map(|draft| (Piece::Draft, draft)));
        for (layer, artifact) in self.layers.iter().enumerate() {
            all.push((Piece::Layer(layer), artifact));
            let bank = self.experts.get(layer).into_iter().flatten().enumerate();
            all.extend(bank.map(|(expert, artifact)| (Piece::Expert(layer, expert), artifact)));
        }
        all
    }

    pub fn size(&self, piece: Piece) -> Option<u64> {
        self.get(piece).map(|artifact| artifact.byte_size)
    }
}

fn head_file(checkpoint: &mut Checkpoint) -> Result<Option<draft_file::DraftFile>, InferError> {
    let beside = checkpoint.directory().join(draft_file::FILE);
    match checkpoint.config().mtp_config {
        Some(_) if beside.is_file() => checkpoint.draft_file().map(Some),
        _ => Ok(None),
    }
}

/// Each piece's size, worked out from the checkpoint's and the head file's
/// headers alone.
pub fn piece_sizes(checkpoint: &mut Checkpoint) -> Result<BTreeMap<Piece, u64>, InferError> {
    let draft = head_file(checkpoint)?;
    let plan = layouts(checkpoint.config(), checkpoint.table(), draft.as_ref().map(|file| file.tensors()))?;
    plan.into_iter().map(|(piece, layout)| Ok((piece, layout.bytes()?))).collect()
}

/// Import the checkpoint in `directory` into `store` as pieces, one piece in
/// memory at a time, then save the piece list (see [`stored_pieces`]).
/// `progress` hears of each piece once saved.
pub async fn import_pieces(
    store: &mut dyn eidetic::Store,
    directory: &Path,
    config: &InklingConfig,
    progress: &mut dyn FnMut(Piece, &LayerArtifact),
) -> Result<InklingPieces, InferError> {
    let mut checkpoint = Checkpoint::open(directory, config)?;
    let mut draft = head_file(&mut checkpoint)?;
    let plan = layouts(config, checkpoint.table(), draft.as_ref().map(|file| file.tensors()))?;
    let mut saved = BTreeMap::new();
    for (piece, layout) in &plan {
        let bytes = build(&mut checkpoint, draft.as_mut(), *piece, layout)?;
        let blob = eidetic::save_payload_sealed(
            store,
            None,
            <eidetic::models::OpaqueBlob as eidetic::typed::TypedPayload>::schema_ref(),
            &bytes,
            vec![],
            eidetic::PrivacyClass::LocalOnly,
            eidetic::ProvenanceRecord::self_imported("local"),
            eidetic::TrustEnvelope::self_asserted(),
            eidetic::Timestamp::ZERO,
        )
        .await
        .map_err(bad_weights)?;
        let artifact = LayerArtifact { blob, byte_size: bytes.len() as u64 };
        progress(*piece, &artifact);
        saved.insert(*piece, artifact);
    }
    let text = &config.text_config;
    let mut take = |piece: Piece| saved.remove(&piece).ok_or_else(|| bad_weights(format!("the import made no {piece:?}")));
    let layers = (0..text.num_hidden_layers).map(|layer| take(Piece::Layer(layer))).collect::<Result<_, _>>()?;
    let experts = (0..text.num_hidden_layers)
        .map(|layer| (0..text.n_routed_experts).map(|expert| take(Piece::Expert(layer, expert))).collect())
        .collect::<Result<_, _>>()?;
    let pieces = InklingPieces {
        config: serde_json::to_value(config).map_err(bad_weights)?,
        embedding: take(Piece::Embedding)?,
        head: take(Piece::Head)?,
        loop_queries: take(Piece::Loop)?,
        vision: take(Piece::Vision)?,
        draft: take(Piece::Draft).ok(),
        layers,
        experts,
        expert_types: (0..text.num_hidden_layers)
            .map(|layer| checkpoint.table()[&format!("{TEXT}layers.{layer}.mlp.experts.w13_weight")].dtype)
            .collect(),
    };
    eidetic::typed::save_typed(
        store,
        &pieces,
        vec![],
        eidetic::PrivacyClass::LocalOnly,
        eidetic::ProvenanceRecord::self_imported("local"),
        eidetic::TrustEnvelope::self_asserted(),
        eidetic::Timestamp::ZERO,
    )
    .await
    .map_err(bad_weights)?;
    Ok(pieces)
}

/// The piece list [`import_pieces`] saved in `store`, and its id. A library
/// holds one Inkling checkpoint.
///
/// # Errors
/// When the store cannot be read, or holds no piece list or several.
pub async fn stored_pieces(store: &mut dyn eidetic::Store) -> Result<(ManifestId, InklingPieces), InferError> {
    let found = eidetic::manifest::list_manifests(store, Some(InklingPieces::schema_ref())).await.map_err(bad_weights)?;
    let [manifest] = found.as_slice() else {
        return Err(bad_weights(format!("the library holds {} Inkling piece lists, not one", found.len())));
    };
    let pieces = eidetic::typed::load_typed(store, &mut eidetic::NoFetcher, manifest.id)
        .await
        .map_err(bad_weights)?
        .ok_or_else(|| bad_weights("the piece list's bytes are missing"))?;
    Ok((manifest.id, pieces))
}

/// One piece's bytes: its header, then each tensor read from the file
/// straight into place.
fn build(
    checkpoint: &mut Checkpoint,
    mut draft: Option<&mut draft_file::DraftFile>,
    piece: Piece,
    layout: &Layout,
) -> Result<Vec<u8>, InferError> {
    let mut bytes = layout.header()?;
    let mut at = bytes.len();
    bytes.resize(at + layout.data_bytes() as usize, 0);
    for entry in &layout.entries {
        let out = &mut bytes[at..at + entry.source.len()];
        match (piece, draft.as_deref_mut()) {
            (Piece::Draft, Some(file)) => file.read_into(&entry.name, entry.source.clone(), out)?,
            (Piece::Draft, None) => return Err(bad_weights("no head file to import")),
            _ => checkpoint.read_into(&entry.name, entry.source.clone(), out)?,
        }
        at += entry.source.len();
    }
    Ok(bytes)
}

/// The pieces in `pieces` that `store` does not hold, found from manifests
/// and blob keys without reading any piece.
pub async fn missing_pieces(store: &mut dyn eidetic::Store, pieces: &[(Piece, LayerArtifact)]) -> Result<Vec<Piece>, InferError> {
    let mut missing = Vec::new();
    for (piece, artifact) in pieces {
        let manifest = eidetic::manifest::load_manifest(store, artifact.blob).await.map_err(bad_weights)?;
        let Some(manifest) = manifest else {
            missing.push(*piece);
            continue;
        };
        if manifest.byte_size != artifact.byte_size || manifest.content_hash != artifact.blob.0 {
            return Err(bad_weights(format!("{piece:?}'s manifest disagrees with the row")));
        }
        let mut held = false;
        for source in &manifest.sources {
            if let eidetic::BlobSource::Local { key } = source {
                held |= store.list(key).await.map_err(bad_weights)?.iter().any(|found| found == key);
            }
        }
        if !held {
            missing.push(*piece);
        }
    }
    Ok(missing)
}

/// A table with the given names, types and shapes, laid end to end.
fn table(entries: impl IntoIterator<Item = (String, Dtype, Vec<usize>)>) -> Tensors {
    let mut at = 0;
    entries
        .into_iter()
        .map(|(name, dtype, shape)| {
            let bytes = (shape.iter().product::<usize>() * dtype.bitsize()).div_ceil(8);
            let info = TensorInfo { dtype, shape, data_offsets: (at, at + bytes) };
            at += bytes;
            (name, info)
        })
        .collect()
}

/// A checkpoint whose bytes come from library pieces through `fetch`. Only
/// the pieces a caller reads are fetched.
pub fn library_checkpoint(config: &InklingConfig, pieces: &InklingPieces, fetch: PieceFetch) -> Result<Checkpoint, InferError> {
    let text = &config.text_config;
    if pieces.layers.len() != text.num_hidden_layers
        || pieces.expert_types.len() != text.num_hidden_layers
        || pieces.experts.iter().any(|bank| bank.len() != text.n_routed_experts)
    {
        return Err(bad_weights("the library row's layers or experts disagree with the config"));
    }
    let formats = pieces
        .expert_types
        .iter()
        .map(|&dtype| ExpertFormat::of(dtype).ok_or_else(|| bad_weights(format!("experts stored as {dtype:?}"))))
        .collect::<Result<Vec<_>, _>>()?;
    let tensors = table(expected(config, &formats).into_iter().map(|(name, (dtype, shape))| (name, dtype, shape)));
    let draft_table = match (&config.mtp_config, &pieces.draft) {
        (Some(draft), Some(_)) => table(
            draft_file::expected(draft, text.vocab_size).into_iter().map(|(name, shape)| (name, Dtype::BF16, shape)),
        ),
        _ => Tensors::new(),
    };
    let source = LibrarySource::new(Arc::new(pieces.clone()), fetch, text.n_routed_experts, draft_table);
    Checkpoint::from_source(Box::new(source), tensors, config)
}

/// What a comparison of two checkpoints covered.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Compared {
    pub tensors: usize,
    pub draft_tensors: usize,
    pub bytes: u64,
}

/// Compare every stored byte of `ours` with `theirs`, the head file's too,
/// one tensor (or one expert's slice) at a time. Errors name the first
/// tensor that differs.
pub fn compare_checkpoints(ours: &mut Checkpoint, theirs: &mut Checkpoint) -> Result<Compared, InferError> {
    let mut compared = Compared::default();
    let experts = ours.config().text_config.n_routed_experts;
    let names: Vec<(String, usize)> = ours.table().iter().map(|(name, info)| (name.clone(), info.data_offsets.1 - info.data_offsets.0)).collect();
    for (name, size) in names {
        let step = match home(&name) {
            Some(Home::PerExpert(_)) => size / experts,
            _ => size,
        };
        for start in (0..size).step_by(step.max(1)) {
            let range = start..start + step;
            let (mut a, mut b) = (vec![0; step], vec![0; step]);
            ours.read_into(&name, range.clone(), &mut a)?;
            theirs.read_into(&name, range, &mut b)?;
            if a != b {
                return Err(bad_weights(format!("{name} differs at bytes from {start}")));
            }
        }
        compared.tensors += 1;
        compared.bytes += size as u64;
    }
    // The head file, when `ours` has one; `theirs` must then have it too.
    if let Ok(mut a) = ours.draft_file() {
        let mut b = theirs.draft_file()?;
        let names: Vec<(String, usize)> =
            a.tensors().iter().map(|(name, info)| (name.clone(), info.data_offsets.1 - info.data_offsets.0)).collect();
        for (name, size) in names {
            let (mut x, mut y) = (vec![0; size], vec![0; size]);
            a.read_into(&name, 0..size, &mut x)?;
            b.read_into(&name, 0..size, &mut y)?;
            if x != y {
                return Err(bad_weights(format!("{} {name} differs", draft_file::FILE)));
            }
            compared.draft_tensors += 1;
            compared.bytes += size as u64;
        }
    }
    Ok(compared)
}

#[cfg(test)]
mod tests;

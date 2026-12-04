// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The import on a checkpoint with every expert format (NVFP4, MXFP8, bf16,
//! f32), filled with varied bytes so a misplaced slice cannot pass.

use std::sync::{Arc, Mutex};

use eidetic::Store as _;

use super::super::checkpoint::tests::{data, formats, tiny_config, write};
use super::super::names::expected;
use super::*;

fn varied(table: &super::super::names::Table) -> BTreeMap<String, Vec<u8>> {
    let mut data = data(table);
    for (name, bytes) in data.iter_mut() {
        if name.ends_with("_amax") || name.ends_with("_outer_scale_denominator") {
            continue;
        }
        let seed = name.len();
        // Below 0x40 every byte keeps bf16, f32 and e4m3 values finite.
        bytes.iter_mut().enumerate().for_each(|(i, b)| *b = ((i * 31 + seed) % 0x3F) as u8);
    }
    data
}

struct Fixture {
    _directory: tempfile::TempDir,
    file: Checkpoint,
    store: Arc<Mutex<eidetic::MemoryBackend>>,
    pieces: InklingPieces,
}

fn fixture() -> Fixture {
    let config = tiny_config();
    let table = expected(&config, &formats());
    let directory = tempfile::tempdir().unwrap();
    write(directory.path(), &table, &varied(&table));
    let mut store = eidetic::MemoryBackend::default();
    let mut seen = Vec::new();
    let pieces =
        pollster::block_on(import_pieces(&mut store, directory.path(), &config, &mut |piece, _| seen.push(piece)))
            .unwrap();
    assert_eq!(seen.len(), pieces.all().len());
    assert_eq!(pollster::block_on(stored_pieces(&mut store)).unwrap().1, pieces);
    let file = Checkpoint::open(directory.path(), &config).unwrap();
    Fixture { _directory: directory, file, store: Arc::new(Mutex::new(store)), pieces }
}

fn library(fixture: &Fixture) -> Checkpoint {
    let store = fixture.store.clone();
    let fetch: PieceFetch =
        Box::new(move |artifact| pollster::block_on(artifact.read(&mut *store.lock().unwrap(), usize::MAX)));
    library_checkpoint(&tiny_config(), &fixture.pieces, fetch).unwrap()
}

#[test]
fn every_format_reads_back_byte_for_byte() {
    let mut fixture = fixture();
    let config = tiny_config();
    // 18 layers of 4 experts, plus embedding, head, loop and vision.
    assert_eq!(fixture.pieces.all().len(), 4 + 18 + 18 * 4);
    assert!(fixture.pieces.draft.is_none());
    let mut ours = library(&fixture);
    let compared = compare_checkpoints(&mut fixture.file, &mut ours).unwrap();
    assert_eq!(compared.tensors, fixture.file.table().len());
    let data: u64 = fixture.file.table().values().map(|info| (info.data_offsets.1 - info.data_offsets.0) as u64).sum();
    assert_eq!(compared.bytes, data);
    for (layer, expert) in [(0, 1), (5, 3), (6, 2), (11, 0), (12, 3), (17, 1)] {
        let (a, b) = (fixture.file.expert(layer, expert).unwrap(), ours.expert(layer, expert).unwrap());
        assert_eq!((a.gate_up, a.down), (b.gate_up, b.down), "layer {layer} expert {expert}");
    }
    for (layer, expert) in [(0, 1), (8, 2)] {
        for tensor in ["w13_weight", "w2_weight"] {
            let (a, b) = (
                fixture.file.stored_matrix(layer, expert, tensor).unwrap(),
                ours.stored_matrix(layer, expert, tensor).unwrap(),
            );
            assert_eq!((a.codes, a.scales, a.factor), (b.codes, b.scales, b.factor));
        }
    }
    // The sizes worked out from the headers are the sizes saved.
    let sizes = piece_sizes(&mut fixture.file).unwrap();
    for (piece, artifact) in fixture.pieces.all() {
        assert_eq!(sizes[&piece], artifact.byte_size, "{piece:?}");
    }
    assert!(ours.draft_file().is_err(), "no head file was imported");
    assert_eq!(config.text_config.num_hidden_layers, fixture.pieces.layers.len());
}

#[test]
fn an_expert_piece_holds_its_slices_and_a_layer_its_denominators() {
    let fixture = fixture();
    let piece = |piece: Piece| {
        let artifact = fixture.pieces.get(piece).unwrap();
        let bytes = pollster::block_on(artifact.read(&mut *fixture.store.lock().unwrap(), usize::MAX)).unwrap();
        let (_, metadata) = safetensors::SafeTensors::read_metadata(&bytes).unwrap();
        let mut names: Vec<(String, Vec<usize>)> =
            metadata.tensors().into_iter().map(|(name, info)| (name, info.shape.clone())).collect();
        names.sort();
        names
    };
    let p = "model.llm.layers.0.mlp.experts.";
    assert_eq!(
        piece(Piece::Expert(0, 2)),
        vec![
            (format!("{p}w13_weight"), vec![1, 64, 32]),
            (format!("{p}w13_weight_amax"), vec![1]),
            (format!("{p}w13_weight_scale"), vec![1, 64, 4]),
            (format!("{p}w2_weight"), vec![1, 64, 16]),
            (format!("{p}w2_weight_amax"), vec![1]),
            (format!("{p}w2_weight_scale"), vec![1, 64, 2]),
        ]
    );
    let layer = piece(Piece::Layer(0));
    assert!(layer.iter().any(|(name, _)| name == &format!("{p}w13_weight_outer_scale_denominator")));
    assert!(layer.iter().any(|(name, _)| name == "model.llm.attn_res.mlp_queries.0"));
    assert!(piece(Piece::Layer(1)).iter().any(|(name, _)| name == "model.llm.attn_res.attn_queries.0"));
    assert_eq!(piece(Piece::Loop).len(), 2);
}

#[test]
fn presence_is_found_without_reading_pieces() {
    let fixture = fixture();
    let all: Vec<(Piece, LayerArtifact)> = fixture.pieces.all().into_iter().map(|(p, a)| (p, a.clone())).collect();
    let mut store = fixture.store.lock().unwrap();
    assert!(pollster::block_on(missing_pieces(&mut *store, &all)).unwrap().is_empty());
    // Drop one piece's bytes, keep its manifest.
    let gone = fixture.pieces.get(Piece::Expert(3, 1)).unwrap();
    pollster::block_on(store.delete(&format!("blob:{}", gone.blob.0.to_hex()))).unwrap();
    let mut empty = eidetic::MemoryBackend::default();
    assert_eq!(pollster::block_on(missing_pieces(&mut *store, &all)).unwrap(), vec![Piece::Expert(3, 1)]);
    assert_eq!(pollster::block_on(missing_pieces(&mut empty, &all)).unwrap().len(), all.len());
}

#[test]
fn a_fetch_returning_other_bytes_is_refused() {
    let fixture = fixture();
    let lying: PieceFetch = Box::new(|artifact| Ok(vec![0; artifact.byte_size as usize]));
    let mut liar = library_checkpoint(&tiny_config(), &fixture.pieces, lying).unwrap();
    let refusal = liar.expert(0, 0).unwrap_err().to_string();
    assert!(refusal.contains("does not match its library reference"), "{refusal}");
}

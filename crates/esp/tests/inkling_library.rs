// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The small Inkling model imported into a layer library on disk and loaded
//! back from it (inkling-body D60): the same stored bytes, the same scores,
//! drafts and image rows as the model loaded from its directory, and the
//! pieces each stage of a D52 split needs.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use burn::tensor::{Device, Int, Tensor, TensorData};
use esp::infer::decoder::Body;
use esp::infer::inkling::library::{
    InklingPieces, compare_checkpoints, import_pieces, library_checkpoint, piece_sizes, stored_pieces,
};
use esp::infer::inkling::{
    Checkpoint, DraftPlacement, Image, InklingConfig, InklingModel, InklingSettings, Piece, PieceFetch, PixelFormat,
    VisionLoad, stage_pieces,
};
use muniment::RedbBackend;

fn directory() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling_tiny")
}

fn config() -> InklingConfig {
    InklingConfig::from_json_bytes(&std::fs::read(directory().join("config.json")).unwrap()).unwrap()
}

struct Library {
    _root: tempfile::TempDir,
    store: Arc<Mutex<RedbBackend>>,
    pieces: InklingPieces,
}

fn import() -> Library {
    let root = tempfile::tempdir().unwrap();
    let mut store = RedbBackend::open(root.path().join("library.redb")).unwrap();
    let imported = pollster::block_on(import_pieces(&mut store, &directory(), &config(), &mut |_, _| ())).unwrap();
    // Readers take the piece list from the library.
    let (_, pieces) = pollster::block_on(stored_pieces(&mut store)).unwrap();
    assert_eq!(pieces, imported);
    Library { _root: root, store: Arc::new(Mutex::new(store)), pieces }
}

fn from_library(library: &Library) -> Checkpoint {
    let store = library.store.clone();
    let fetch: PieceFetch =
        Box::new(move |artifact| pollster::block_on(artifact.read(&mut *store.lock().unwrap(), usize::MAX)));
    library_checkpoint(&library.pieces.parse_config().unwrap(), &library.pieces, fetch).unwrap()
}

#[test]
fn the_fixture_imports_as_one_piece_per_part_layer_and_expert() {
    let library = import();
    let pieces = library.pieces.all();
    // Embedding, head, loop, vision, draft; 24 layers of 4 experts.
    assert_eq!(pieces.len(), 5 + 24 + 24 * 4);
    assert!(library.pieces.draft.is_some());
    let mut file = Checkpoint::open(&directory(), &config()).unwrap();
    let sizes = piece_sizes(&mut file).unwrap();
    assert_eq!(sizes.len(), pieces.len());
    for (piece, artifact) in &pieces {
        assert_eq!(sizes[piece], artifact.byte_size, "{piece:?}");
    }
    let mut ours = from_library(&library);
    let compared = compare_checkpoints(&mut file, &mut ours).unwrap();
    // Every byte after each file's header (75,728 and 5,088 bytes long).
    let data = |name: &str, header: u64| std::fs::metadata(directory().join(name)).unwrap().len() - 8 - header;
    assert_eq!(compared.bytes, data("model.safetensors", 75_728) + data("mtp.safetensors", 5_088));
    println!("{compared:?}");
    assert_eq!(compared.tensors, file.tensors().count());
    assert_eq!(compared.draft_tensors, 54);
}

fn ids(tokens: &[i64]) -> Tensor<1, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [tokens.len()]), &Device::flex())
}

fn flat<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data().try_to_vec::<f32>().unwrap()
}

fn images() -> Vec<Image> {
    let json: serde_json::Value =
        serde_json::from_slice(include_bytes!("fixtures/inkling_tiny/reference_image.json")).unwrap();
    json["images"]
        .as_array()
        .unwrap()
        .iter()
        .map(|image| {
            let format = if image["format"] == "rgba" { PixelFormat::Rgba } else { PixelFormat::Rgb };
            let bytes: Vec<u8> = serde_json::from_value(image["bytes"].clone()).unwrap();
            let side = |key: &str| image[key].as_u64().unwrap() as usize;
            Image::new(side("width"), side("height"), format, bytes).unwrap()
        })
        .collect()
}

/// Scores of a prompt read in pieces, then a greedy continuation, a draft
/// after it and the rows of the fixture's images.
fn run(model: &InklingModel) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
    let json: serde_json::Value = serde_json::from_slice(include_bytes!("fixtures/inkling_tiny/reference.json")).unwrap();
    let prompt: Vec<i64> = serde_json::from_value(json["prompt"].clone()).unwrap();
    let mut state = model.new_state();
    let (mut scores, mut at) = (Vec::new(), 0);
    for piece in [1, 2, 5, prompt.len() - 8] {
        let hidden = model.read_row(model.embed_row(ids(&prompt[at..at + piece])), &mut state).unwrap();
        scores.extend(flat(model.scores(hidden)));
        at += piece;
    }
    let mut tokens = Vec::new();
    let mut last = scores[scores.len() - model.vocab_size()..].to_vec();
    for _ in 0..6 {
        let best = (0..last.len()).max_by(|&a, &b| last[a].total_cmp(&last[b])).unwrap() as i64;
        tokens.push(best as u32);
        let input = Tensor::<2, Int>::from_data(TensorData::new(vec![best], [1, 1]), &Device::flex());
        last = flat(model.read(input, &mut state).unwrap());
        scores.extend(&last);
    }
    let draft = model.draft(&state, *tokens.last().unwrap()).unwrap();
    tokens.extend(draft.tokens);
    scores.extend(flat(draft.logits));
    (scores, tokens, flat(model.image_rows(&images()).unwrap()))
}

#[test]
fn the_library_model_scores_bit_for_bit_as_the_directory_model() {
    let library = import();
    let settings = InklingSettings {
        draft: DraftPlacement::Body,
        vision_load: VisionLoad::AtOpen,
        expert_cache_bytes: 0,
        ..InklingSettings::default()
    };
    let file = InklingModel::load(Checkpoint::open(&directory(), &config()).unwrap(), &settings, &Device::flex()).unwrap();
    let ours = InklingModel::load(from_library(&library), &settings, &Device::flex()).unwrap();
    let (a, b) = (run(&file), run(&ours));
    assert_eq!(a.1, b.1, "tokens");
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.0), bits(&b.0), "scores and draft logits");
    assert_eq!(bits(&a.2), bits(&b.2), "image rows");
    println!("{} scores, {} tokens, {} image values equal to the bit", a.0.len(), a.1.len(), a.2.len());
}

#[test]
fn each_stage_needs_its_layers_experts_and_edges() {
    let library = import();
    let config = config();
    let size = |piece| library.pieces.size(piece);
    let stages: Vec<_> = [0..6, 6..18, 18..24]
        .into_iter()
        .map(|layers| stage_pieces(&config, layers, false, false, size).unwrap())
        .collect();
    let has = |stage: usize, piece| stages[stage].pieces.iter().any(|(p, _)| *p == piece);
    assert!(has(0, Piece::Embedding) && !has(0, Piece::Head) && !has(0, Piece::Loop));
    assert!(has(1, Piece::Loop) && !has(1, Piece::Embedding) && !has(1, Piece::Head));
    assert!(has(2, Piece::Head) && has(2, Piece::Expert(23, 3)) && !has(2, Piece::Layer(17)));
    assert_eq!(stages.iter().map(|stage| stage.pieces.len()).collect::<Vec<_>>(), [1 + 30, 1 + 60, 1 + 30]);
    // The three stages and the optional parts cover the row exactly once.
    let parts = [library.pieces.vision.byte_size, library.pieces.draft.as_ref().unwrap().byte_size];
    let all: u64 = library.pieces.all().iter().map(|(_, artifact)| artifact.byte_size).sum();
    assert_eq!(stages.iter().map(|stage| stage.bytes).sum::<u64>() + parts.iter().sum::<u64>(), all);
    let whole = stage_pieces(&config, 0..24, true, true, size).unwrap();
    assert_eq!((whole.pieces.len(), whole.bytes), (library.pieces.all().len(), all));
    // Drafting on the first stage brings the head with it.
    let drafting = stage_pieces(&config, 0..6, false, true, size).unwrap();
    assert!(drafting.pieces.iter().any(|(p, _)| *p == Piece::Head));
    for refused in [0..5, 3..18, 6..6, 18..25] {
        assert!(stage_pieces(&config, refused.clone(), false, false, size).is_err(), "{refused:?}");
    }
    for stage in &stages {
        println!("layers {:?}: {} pieces, {} bytes", stage.layers, stage.pieces.len(), stage.bytes);
    }
}

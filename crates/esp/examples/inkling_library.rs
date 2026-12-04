// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The Inkling checkpoint as layer-library pieces (inkling-body D60).
//!
//! `plan MODEL_DIR`: each D52 stage's pieces and bytes, from the headers.
//! `import MODEL_DIR LIBRARY_REDB INDEX_JSON`: save every piece, one at a
//! time, and write the row's pieces as JSON.
//! `verify MODEL_DIR LIBRARY_REDB INDEX_JSON`: compare every stored byte.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use esp::infer::inkling::library::{InklingPieces, compare_checkpoints, import_pieces, library_checkpoint, piece_sizes};
use esp::infer::inkling::{Checkpoint, InklingConfig, Piece, PieceFetch, stage_pieces};

type Failure = Box<dyn std::error::Error>;

fn config(directory: &std::path::Path) -> Result<InklingConfig, Failure> {
    Ok(InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json"))?)?)
}

fn plan(directory: PathBuf) -> Result<(), Failure> {
    let config = config(&directory)?;
    let sizes = piece_sizes(&mut Checkpoint::open(&directory, &config)?)?;
    let size = |piece| sizes.get(&piece).copied();
    let total: u64 = sizes.values().sum();
    let gb = |bytes: u64| bytes as f64 / 1e9;
    println!("{} pieces, {total} bytes ({:.3} GB)", sizes.len(), gb(total));
    for piece in [Piece::Embedding, Piece::Head, Piece::Loop, Piece::Vision, Piece::Draft] {
        println!("  {piece:?}: {} bytes", size(piece).unwrap_or(0));
    }
    let layers = config.text_config.num_hidden_layers;
    let experts: Vec<u64> = (0..layers).map(|l| sizes[&Piece::Expert(l, 0)]).collect();
    println!("  one expert by layer: {experts:?}");
    let (start, end) = (config.text_config.loop_config.core_start, config.text_config.loop_config.core_end);
    for layers in [0..start, start..end, end..layers] {
        let stage = stage_pieces(&config, layers.clone(), false, false, size)?;
        let expert_bytes: u64 =
            stage.pieces.iter().filter(|(p, _)| matches!(p, Piece::Expert(..))).map(|(_, b)| b).sum();
        println!(
            "layers {layers:?}: {} pieces, {} bytes ({:.3} GB), of which experts {} bytes",
            stage.pieces.len(),
            stage.bytes,
            gb(stage.bytes),
            expert_bytes
        );
    }
    Ok(())
}

fn import(directory: PathBuf, library: PathBuf, index: PathBuf) -> Result<(), Failure> {
    let config = config(&directory)?;
    let mut store = muniment::RedbBackend::open(&library)?;
    let started = Instant::now();
    let (mut count, mut bytes) = (0usize, 0u64);
    let pieces = pollster::block_on(import_pieces(&mut store, &directory, &config, &mut |piece, artifact| {
        count += 1;
        bytes += artifact.byte_size;
        if !matches!(piece, Piece::Expert(_, e) if e > 0) {
            println!("{piece:?} {} bytes; {count} pieces, {bytes} bytes, {:.0} s", artifact.byte_size, started.elapsed().as_secs_f64());
        }
    }))?;
    std::fs::write(&index, serde_json::to_vec_pretty(&pieces)?)?;
    let on_disk = std::fs::metadata(&library)?.len();
    println!("imported {count} pieces, {bytes} bytes in {:.0} s; library file {on_disk} bytes", started.elapsed().as_secs_f64());
    Ok(())
}

fn verify(directory: PathBuf, library: PathBuf, index: PathBuf) -> Result<(), Failure> {
    let config = config(&directory)?;
    let pieces: InklingPieces = serde_json::from_slice(&std::fs::read(&index)?)?;
    let store = Arc::new(Mutex::new(muniment::RedbBackend::open(&library)?));
    let fetch: PieceFetch =
        Box::new(move |artifact| pollster::block_on(artifact.read(&mut *store.lock().unwrap(), usize::MAX)));
    let started = Instant::now();
    let mut ours = library_checkpoint(&config, &pieces, fetch)?;
    let compared = compare_checkpoints(&mut Checkpoint::open(&directory, &config)?, &mut ours)?;
    println!("{compared:?} equal in {:.0} s", started.elapsed().as_secs_f64());
    Ok(())
}

fn main() -> Result<(), Failure> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let usage = "usage: inkling_library plan MODEL_DIR | import|verify MODEL_DIR LIBRARY_REDB INDEX_JSON";
    match (args.first().and_then(|a| a.to_str()), &args[..]) {
        (Some("plan"), [_, directory]) => plan(directory.clone()),
        (Some("import"), [_, directory, library, index]) => import(directory.clone(), library.clone(), index.clone()),
        (Some("verify"), [_, directory, library, index]) => verify(directory.clone(), library.clone(), index.clone()),
        _ => Err(usage.into()),
    }
}

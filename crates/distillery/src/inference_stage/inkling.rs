// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Inkling stages over the stage service (inkling-body P6, D52 to D54): the
//! coordinator's chain, and factories that serve a stage read from a
//! checkpoint directory or from the layer library's pieces (D60).

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use esp::infer::InferError;
use esp::infer::decoder::DecoderDevice;
use esp::infer::decoder::stage::WireCall;
use esp::infer::inkling::stage::{
    InklingStage, InklingStages, StagePass, decode_pass, encode_pass, validate_range,
};
use esp::infer::inkling::library::{library_checkpoint, missing_pieces, stored_pieces};
use esp::infer::inkling::{Checkpoint, InklingConfig, InklingSettings, PieceFetch, stage_pieces};
use esp::infer::provider::ExecutionPlacement;

use super::chain::peer_label;
use super::{StageChain, StageFactory, StageOperation, StageRequest, StageRuntime};
use crate::gpu::GpuAccess;

/// A [`StageChain`] whose peers serve Inkling stages, cut where D52 allows.
#[derive(Debug)]
pub struct InklingChain {
    chain: Arc<StageChain>,
    config: InklingConfig,
}

impl InklingChain {
    /// `chain`'s hidden width must be `config`'s and each range a D52 cut.
    pub fn new(chain: Arc<StageChain>, config: InklingConfig) -> Result<Self, String> {
        if chain.width != config.text_config.hidden_size {
            return Err("inkling chain width differs from the config".into());
        }
        for peer in &chain.peers {
            validate_range(&config, peer.request.range).map_err(|e| e.to_string())?;
        }
        Ok(Self { chain, config })
    }

    /// The chain, for its traffic, readiness and finish.
    pub fn chain(&self) -> &Arc<StageChain> {
        &self.chain
    }
}

impl InklingStages for InklingChain {
    fn forward(&self, call: WireCall, pass: StagePass) -> Result<StagePass, InferError> {
        let chain = &self.chain;
        if chain.finished.load(Ordering::SeqCst) {
            return Err(InferError::StageUnavailable("stage placement retired".into()));
        }
        let device = pass.hidden.device();
        let now = std::time::Instant::now();
        let limit = chain.settings.max_hidden_bytes;
        let mut bytes = zeroize::Zeroizing::new(encode_pass(pass, limit).map_err(|e| {
            InferError::StageUnavailable(format!("inkling stage pass is unavailable: {e}"))
        })?);
        for peer in &chain.peers {
            let sent = bytes.len() as u64;
            bytes = zeroize::Zeroizing::new(
                chain
                    .runtime
                    .block_on(chain.call(peer, call, 0, &bytes, StageOperation::Forward))
                    .map_err(InferError::StageUnavailable)?,
            );
            let mut traffic = chain.traffic.lock().unwrap();
            traffic.payload_bytes_sent += sent;
            traffic.payload_bytes_received += bytes.len() as u64;
        }
        let pass = decode_pass(&bytes, &self.config, chain.max_seq, limit, &device)?;
        let mut traffic = chain.traffic.lock().unwrap();
        traffic.forwards += 1;
        traffic.elapsed_seconds += now.elapsed().as_secs_f64();
        Ok(pass)
    }

    /// A failure here makes the model restart the run from the first token
    /// (D70), so it is recorded in the chain's traffic.
    fn rewind(&self, call: WireCall, to: usize) -> Result<(), InferError> {
        for peer in &self.chain.peers {
            let error = match self
                .chain
                .runtime
                .block_on(self.chain.call(peer, call, to, &[], StageOperation::Rewind))
            {
                Ok(reply) if reply == b"rewound" => continue,
                Ok(_) => "stage did not rewind".to_string(),
                Err(error) => error,
            };
            self.chain.traffic.lock().unwrap().restarts.push(ExecutionPlacement {
                at_token: to,
                device: peer_label(peer),
                reason: format!("stage rewind failed ({error}); run restarted from the first token"),
            });
            return Err(InferError::StageUnavailable(error));
        }
        Ok(())
    }
}

/// Serve the granted range of the Inkling checkpoint in `directory`. The job's
/// loader and session must be the ones named here. A GPU stage holds the mesh
/// background guard as the library factory's does.
pub fn inkling_directory_stage_factory(
    directory: PathBuf,
    settings: InklingSettings,
    device: DecoderDevice,
    loader: String,
    session: String,
    gpu: Option<GpuAccess>,
) -> Arc<StageFactory> {
    stage_factory(settings, device, loader, session, gpu, move |_| {
        let config = std::fs::read(directory.join("config.json")).map_err(|e| e.to_string())?;
        let config = InklingConfig::from_json_bytes(&config).map_err(|e| e.to_string())?;
        Checkpoint::open(&directory, &config).map_err(|e| e.to_string())
    })
}

/// Serve the granted range from the Inkling pieces in `library` (D60). The
/// request's row must be the library's piece list, and the library must hold
/// every piece the range needs; only those are read.
pub fn inkling_library_stage_factory<B: eidetic::Store + Send + 'static>(
    library: Arc<tokio::sync::Mutex<B>>,
    settings: InklingSettings,
    device: DecoderDevice,
    loader: String,
    session: String,
    gpu: Option<GpuAccess>,
) -> Arc<StageFactory> {
    stage_factory(settings, device, loader, session, gpu, move |request| {
        let mut store = library.blocking_lock();
        let (row, pieces) = pollster::block_on(stored_pieces(&mut *store)).map_err(|e| e.to_string())?;
        if row != request.row {
            return Err("stage row is not this library's Inkling piece list".into());
        }
        let config = pieces.parse_config().map_err(|e| e.to_string())?;
        let range = request.range.first..request.range.end;
        let needed = stage_pieces(&config, range, false, false, |piece| pieces.size(piece))
            .map_err(|e| e.to_string())?;
        let needed: Vec<_> = needed
            .pieces
            .iter()
            .filter_map(|(piece, _)| Some((*piece, pieces.get(*piece)?.clone())))
            .collect();
        let missing = pollster::block_on(missing_pieces(&mut *store, &needed)).map_err(|e| e.to_string())?;
        if !missing.is_empty() {
            return Err(format!("the library lacks {} of the stage's pieces", missing.len()));
        }
        drop(store);
        let store = library.clone();
        let fetch: PieceFetch = Box::new(move |artifact| {
            pollster::block_on(artifact.read(&mut *store.blocking_lock(), usize::MAX))
        });
        library_checkpoint(&config, &pieces, fetch).map_err(|e| e.to_string())
    })
}

fn stage_factory(
    settings: InklingSettings,
    device: DecoderDevice,
    loader: String,
    session: String,
    gpu: Option<GpuAccess>,
    open: impl Fn(&StageRequest) -> Result<Checkpoint, String> + Send + Sync + 'static,
) -> Arc<StageFactory> {
    Arc::new(move |request, control| {
        if request.loader != loader || request.session != session {
            return Err("stage loader or session differs from this host's checkpoint".into());
        }
        control.check().map_err(|e| e.to_string())?;
        let guard = gpu
            .as_ref()
            .map(|access| {
                access
                    .try_background()
                    .ok_or("stage GPU is reclaimed or occupied".to_string())
            })
            .transpose()?;
        let stage = InklingStage::load(open(request)?, &settings, request.range, &device)
            .map_err(|e| e.to_string())?;
        control.check().map_err(|e| e.to_string())?;
        Ok(match guard {
            Some(guard) => StageRuntime::guarded(stage, guard),
            None => StageRuntime::cpu(stage),
        })
    })
}

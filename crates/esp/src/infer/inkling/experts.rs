// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The experts a forward pass asks for, read from the checkpoint on first use
//! and kept up to a byte budget; the least recently used go first. Held
//! decoded as f32 an expert takes 31.9 MB (all of the published model's would
//! be 98 GB); held as stored, 4.48 MB (NVFP4) or 8.21 MB (MXFP8).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use burn::tensor::{Device, Tensor, TensorData};

use super::probe::{self, Cat};
use super::stored::{self, bytes_held};
use super::Checkpoint;
use crate::infer::InferError;

/// How the routed experts are held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertHold {
    /// Decoded to f32.
    Decoded,
    /// Burn's packed NVFP4 or MXFP8 tensors built from the file's codes and
    /// scales. A layer the file stores as plain floats is held decoded.
    AsStored,
}

pub(super) struct ExpertTensors {
    /// `[hidden, 2 * intermediate]`: gate columns, then up columns.
    pub gate_up: Tensor<2>,
    /// `[intermediate, hidden]`.
    pub down: Tensor<2>,
}

struct Entry {
    tensors: Arc<ExpertTensors>,
    used: u64,
    bytes: usize,
}

#[derive(Default)]
struct Held {
    experts: HashMap<(usize, usize), Entry>,
    clock: u64,
    bytes: usize,
}

pub(super) struct Experts {
    checkpoint: Mutex<Checkpoint>,
    held: Mutex<Held>,
    /// Bytes of experts kept at once; at least one expert is always kept.
    budget: usize,
    hold: ExpertHold,
    hidden: usize,
    intermediate: usize,
    device: Device,
}

fn poisoned<T>(_: T) -> InferError {
    InferError::Backend("inkling: an expert lock was poisoned".into())
}

impl Experts {
    pub(super) fn new(checkpoint: Checkpoint, budget: usize, hold: ExpertHold, device: Device) -> Self {
        let text = &checkpoint.config().text_config;
        let (hidden, intermediate) = (text.hidden_size, text.intermediate_size);
        Self {
            budget,
            hold,
            checkpoint: Mutex::new(checkpoint),
            held: Mutex::default(),
            hidden,
            intermediate,
            device,
        }
    }

    /// Whether `layer`'s experts are held as stored, and the bytes one takes.
    fn plan(&self, checkpoint: &Checkpoint, layer: usize) -> (bool, usize) {
        let values = 3 * self.hidden * self.intermediate;
        let stored = match self.hold {
            ExpertHold::AsStored => bytes_held(checkpoint.expert_format(layer), values),
            ExpertHold::Decoded => None,
        };
        stored.map_or((false, values * size_of::<f32>()), |bytes| (true, bytes))
    }

    pub(super) fn get(&self, layer: usize, expert: usize) -> Result<Arc<ExpertTensors>, InferError> {
        let _span = probe::span(Cat::Lookup);
        let mut held = self.held.lock().map_err(poisoned)?;
        held.clock += 1;
        let now = held.clock;
        if let Some(entry) = held.experts.get_mut(&(layer, expert)) {
            entry.used = now;
            probe::used(layer, expert, true);
            return Ok(entry.tensors.clone());
        }
        probe::used(layer, expert, false);
        let mut checkpoint = self.checkpoint.lock().map_err(poisoned)?;
        let (as_stored, bytes) = self.plan(&checkpoint, layer);
        // Make room before building, so the device never holds both.
        while !held.experts.is_empty() && held.bytes + bytes > self.budget {
            let Some(oldest) = held.experts.iter().min_by_key(|(_, entry)| entry.used).map(|(key, _)| *key) else {
                break;
            };
            if let Some(gone) = held.experts.remove(&oldest) {
                held.bytes -= gone.bytes;
            }
        }
        let tensors = if as_stored {
            stored::build(&mut checkpoint, layer, expert, &self.device)?
        } else {
            let read = {
                let _span = probe::span(Cat::MissRead);
                checkpoint.expert(layer, expert)?
            };
            let (h, i) = (self.hidden, self.intermediate);
            let _span = probe::span(Cat::MissUpload);
            ExpertTensors {
                gate_up: Tensor::<2>::from_data(TensorData::new(read.gate_up, [2 * i, h]), &self.device)
                    .swap_dims(0, 1),
                down: Tensor::<2>::from_data(TensorData::new(read.down, [h, i]), &self.device).swap_dims(0, 1),
            }
        };
        let tensors = Arc::new(tensors);
        held.bytes += bytes;
        held.experts.insert((layer, expert), Entry { tensors: tensors.clone(), used: now, bytes });
        Ok(tensors)
    }
}

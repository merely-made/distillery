// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The experts a forward pass asks for, decoded from the checkpoint on first
//! use and kept as f32 tensors up to a byte budget; the least recently used
//! go first. All of the published model's experts as f32 would be 98 GB.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use burn::tensor::{Device, Tensor, TensorData};

use super::Checkpoint;
use crate::infer::InferError;

pub(super) struct ExpertTensors {
    /// `[hidden, 2 * intermediate]`: gate columns, then up columns.
    pub gate_up: Tensor<2>,
    /// `[intermediate, hidden]`.
    pub down: Tensor<2>,
}

#[derive(Default)]
struct Held {
    experts: HashMap<(usize, usize), (Arc<ExpertTensors>, u64)>,
    clock: u64,
}

pub(super) struct Experts {
    checkpoint: Mutex<Checkpoint>,
    held: Mutex<Held>,
    /// Experts kept at once: the budget over one expert's size, at least one.
    capacity: usize,
    hidden: usize,
    intermediate: usize,
    device: Device,
}

fn poisoned<T>(_: T) -> InferError {
    InferError::Backend("inkling: an expert lock was poisoned".into())
}

impl Experts {
    pub(super) fn new(checkpoint: Checkpoint, budget_bytes: usize, device: Device) -> Self {
        let text = &checkpoint.config().text_config;
        let (hidden, intermediate) = (text.hidden_size, text.intermediate_size);
        let one = 3 * hidden * intermediate * size_of::<f32>();
        Self {
            capacity: (budget_bytes / one).max(1),
            checkpoint: Mutex::new(checkpoint),
            held: Mutex::default(),
            hidden,
            intermediate,
            device,
        }
    }

    pub(super) fn get(&self, layer: usize, expert: usize) -> Result<Arc<ExpertTensors>, InferError> {
        let mut held = self.held.lock().map_err(poisoned)?;
        held.clock += 1;
        let now = held.clock;
        if let Some((tensors, used)) = held.experts.get_mut(&(layer, expert)) {
            *used = now;
            return Ok(tensors.clone());
        }
        let read = self.checkpoint.lock().map_err(poisoned)?.expert(layer, expert)?;
        let (h, i) = (self.hidden, self.intermediate);
        let tensors = Arc::new(ExpertTensors {
            gate_up: Tensor::<2>::from_data(TensorData::new(read.gate_up, [2 * i, h]), &self.device).swap_dims(0, 1),
            down: Tensor::<2>::from_data(TensorData::new(read.down, [h, i]), &self.device).swap_dims(0, 1),
        });
        while held.experts.len() >= self.capacity {
            let Some(oldest) = held.experts.iter().min_by_key(|(_, (_, used))| *used).map(|(key, _)| *key) else {
                break;
            };
            held.experts.remove(&oldest);
        }
        held.experts.insert((layer, expert), (tensors.clone(), now));
        Ok(tensors)
    }
}

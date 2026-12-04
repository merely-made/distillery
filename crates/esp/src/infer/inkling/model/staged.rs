// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The body with its layers in stages (inkling-body P6, D54). The embeddings,
//! the output embedding, the vision encoder and the draft head stay here; a
//! read sends the rows through the stages and gets back every row's
//! final-norm output and, when drafting, the states the head reads.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use burn::tensor::Device;

use super::super::stage::{InklingStages, StagePass};
use super::super::{Checkpoint, InklingSettings};
use super::{InklingModel, InklingState, Layers};
use crate::infer::InferError;
use crate::infer::decoder::stage::WireCall;

static RUNS: AtomicU64 = AtomicU64::new(1);

/// A run id for a new state.
pub(super) fn next_run() -> u64 {
    RUNS.fetch_add(1, Relaxed)
}

impl InklingModel {
    /// The body without its layers, which `stages` run in order, all of them
    /// once. Reads every weight but the layers' and the experts'.
    ///
    /// # Errors
    /// As [`InklingModel::load`].
    pub fn load_staged(
        checkpoint: Checkpoint,
        settings: &InklingSettings,
        device: &Device,
        stages: Box<dyn InklingStages>,
    ) -> Result<Self, InferError> {
        Self::open(checkpoint, settings, device, Some(stages))
    }

    /// Whether the layers run in stages.
    pub fn is_staged(&self) -> bool {
        matches!(self.layers, Layers::Staged(_))
    }

    pub(super) fn staged_read(
        &self,
        stages: &dyn InklingStages,
        pass: StagePass,
        state: &InklingState,
        capture: bool,
    ) -> Result<StagePass, InferError> {
        stages.forward(WireCall { run: state.run, start: state.position, capture }, pass)
    }

    /// Drop the stages' positions after `to`; nothing for local layers.
    pub(super) fn cut_stages(&self, state: &InklingState, to: usize) -> Result<(), InferError> {
        match &self.layers {
            Layers::Staged(stages) => {
                stages.rewind(WireCall { run: state.run, start: state.position, capture: false }, to)
            }
            Layers::Local(_) => Ok(()),
        }
    }
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! One Inkling stage as a host holds it: its layers, their experts and one
//! run's state; and a chain of such stages in this process.

use std::sync::Mutex;

use burn::tensor::Device;

use super::super::experts::Experts;
use super::super::model::stack::{Slot, Stack, Step};
use super::super::ops::cut;
use super::super::weights::Span;
use super::super::{Checkpoint, InklingConfig, InklingSettings};
use super::{InklingStages, StagePass, decode_pass, encode_pass, validate_range};
use crate::infer::InferError;
use crate::infer::decoder::stage::{LayerRange, ServedStage, WireCall};

/// One run's state in a stage.
struct Run {
    id: Option<u64>,
    position: usize,
    slots: Vec<Slot>,
    /// A read or cut that stopped part way; only a read at 0 clears it.
    failed: bool,
}

/// The layers of one range and nothing else of the model: no embeddings,
/// output embedding, vision encoder or draft head.
pub struct InklingStage {
    stack: Stack,
    experts: Experts,
    run: Mutex<Run>,
}

impl std::fmt::Debug for InklingStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InklingStage").field("range", &self.range()).finish_non_exhaustive()
    }
}

fn mismatch() -> InferError {
    InferError::InvalidRequest("inkling stage: run or position mismatch; restart from position 0".into())
}

impl InklingStage {
    /// Read layers `range` (refused unless cut where [`validate_range`]
    /// allows) from `checkpoint`; experts are read on first use, as the
    /// whole body reads them. Rewinds reach as far as the body's do.
    pub fn load(
        mut checkpoint: Checkpoint,
        settings: &InklingSettings,
        range: LayerRange,
        device: &Device,
    ) -> Result<Self, InferError> {
        let config = checkpoint.config().clone();
        validate_range(&config, range)?;
        let spare = settings.rewind_depth.unwrap_or_else(|| config.mtp_config.as_ref().map_or(0, |head| head.block_size));
        let weights = Span::read(&mut checkpoint, device, settings.ordinary, range.first..range.end)?;
        let experts = Experts::new(
            checkpoint,
            settings.expert_cache_bytes,
            settings.expert_host_cache_bytes,
            settings.experts,
            device.clone(),
        );
        let stack = Stack { config, device: device.clone(), weights, spare };
        let run = Mutex::new(Run { id: None, position: 0, slots: Vec::new(), failed: false });
        Ok(Self { stack, experts, run })
    }

    pub fn range(&self) -> LayerRange {
        let range = &self.stack.weights.range;
        LayerRange { first: range.start, end: range.end }
    }
    pub fn config(&self) -> &InklingConfig {
        &self.stack.config
    }
    pub fn device(&self) -> &Device {
        &self.stack.device
    }

    /// Read `pass` through this stage's layers.
    pub fn forward(&self, call: WireCall, pass: StagePass) -> Result<StagePass, InferError> {
        let text = &self.stack.config.text_config;
        let [tokens, width] = pass.hidden.dims();
        if pass.finished
            || tokens == 0
            || width != text.hidden_size
            || call.start.checked_add(tokens).is_none_or(|end| end > text.model_max_length)
        {
            return Err(InferError::InvalidRequest("inkling stage: pass shape or context".into()));
        }
        let wanted = match (call.capture, &self.stack.config.mtp_config) {
            (false, _) => &[][..],
            (true, Some(head)) => head.captured_visits(),
            (true, None) => return Err(InferError::InvalidRequest("inkling stage: the config has no draft head".into())),
        };
        let mut run = self.run.lock().map_err(|_| InferError::Backend("inkling stage poisoned".into()))?;
        if call.start == 0 {
            *run = Run { id: Some(call.run), position: 0, slots: vec![Slot::default(); self.stack.slots()], failed: false };
        }
        if run.failed || run.id != Some(call.run) || run.position != call.start {
            return Err(mismatch());
        }
        run.failed = true;
        let mut step = Step::new(text, call.start, tokens, self.stack.spare, &self.stack.device);
        let out = self.stack.run(&self.experts, pass, &mut run.slots, &mut step, wanted)?;
        run.position += tokens;
        run.failed = false;
        Ok(out)
    }

    /// Drop positions after `to`, within the rewind depth; 0 empties the run.
    pub fn rewind(&self, call: WireCall, to: usize) -> Result<(), InferError> {
        let mut run = self.run.lock().map_err(|_| InferError::Backend("inkling stage poisoned".into()))?;
        if run.failed || run.id != Some(call.run) || run.position != call.start || to > call.start {
            return Err(mismatch());
        }
        let drop = call.start - to;
        if drop == 0 {
            return Ok(());
        }
        if to == 0 {
            run.slots.iter_mut().for_each(|slot| *slot = Slot::default());
            run.position = 0;
            return Ok(());
        }
        if drop > self.stack.spare {
            return Err(InferError::InvalidRequest("inkling stage: a rewind past its depth".into()));
        }
        run.failed = true;
        for slot in &mut run.slots {
            let cuts = [cut(&mut slot.keys, 1, drop), cut(&mut slot.values, 1, drop)];
            let tails = slot.tails.iter_mut().map(|tail| cut(tail, 0, drop));
            if cuts.into_iter().chain(tails).any(|done| done.is_err()) {
                return Err(InferError::InvalidRequest("inkling stage: a cut past what is kept".into()));
            }
        }
        run.position = to;
        run.failed = false;
        Ok(())
    }
}

impl ServedStage for InklingStage {
    fn forward_wire(&self, call: WireCall, bytes: &[u8], limit: usize) -> Result<Vec<u8>, InferError> {
        let max_tokens = self.stack.config.text_config.model_max_length;
        let pass = decode_pass(bytes, &self.stack.config, max_tokens, limit, &self.stack.device)?;
        encode_pass(self.forward(call, pass)?, limit)
    }
    fn rewind(&self, call: WireCall, to: usize) -> Result<(), InferError> {
        InklingStage::rewind(self, call, to)
    }
    fn drain(&self) -> Result<(), InferError> {
        self.stack.device.sync().map_err(|e| InferError::Backend(format!("drain inkling stage: {e}")))
    }
}

/// Stages held in this process, run in order; every hop crosses the v2 wire,
/// as it would between hosts.
#[derive(Debug)]
pub struct LocalStages {
    stages: Vec<InklingStage>,
    limit: usize,
}

impl LocalStages {
    /// `stages` must cover the model's layers once, in order. `limit` bounds
    /// each frame in bytes.
    pub fn new(stages: Vec<InklingStage>, limit: usize) -> Result<Self, InferError> {
        let layers = stages.first().map(|stage| stage.config().text_config.num_hidden_layers);
        let mut end = 0;
        for stage in &stages {
            if stage.range().first != end {
                return Err(InferError::InvalidConfig("inkling stages leave a gap or overlap".into()));
            }
            end = stage.range().end;
        }
        if layers != Some(end) {
            return Err(InferError::InvalidConfig("inkling stages do not cover every layer".into()));
        }
        Ok(Self { stages, limit })
    }
}

impl InklingStages for LocalStages {
    fn forward(&self, call: WireCall, pass: StagePass) -> Result<StagePass, InferError> {
        let mut bytes = encode_pass(pass, self.limit)?;
        for stage in &self.stages {
            bytes = stage.forward_wire(call, &bytes, self.limit)?;
        }
        let last = &self.stages[self.stages.len() - 1];
        let max_tokens = last.config().text_config.model_max_length;
        decode_pass(&bytes, last.config(), max_tokens, self.limit, last.device())
    }
    fn rewind(&self, call: WireCall, to: usize) -> Result<(), InferError> {
        self.stages.iter().try_for_each(|stage| stage.rewind(call, to))
    }
}

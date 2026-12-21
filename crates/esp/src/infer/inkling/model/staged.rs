use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use burn::tensor::Device;

use super::super::stage::{InklingStages, StagePass};
use super::super::{Checkpoint, InklingSettings};
use super::{InklingModel, InklingState, Layers};
use crate::infer::InferError;
use crate::infer::decoder::stage::WireCall;

static RUNS: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_run() -> u64 {
    RUNS.fetch_add(1, Relaxed)
}

impl InklingModel {
    pub fn load_staged(
        checkpoint: Checkpoint,
        settings: &InklingSettings,
        device: &Device,
        stages: Box<dyn InklingStages>,
    ) -> Result<Self, InferError> {
        Self::open(checkpoint, settings, device, Some(stages))
    }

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

    pub(super) fn cut_stages(&self, state: &InklingState, to: usize) -> Result<(), InferError> {
        match &self.layers {
            Layers::Staged(stages) => {
                stages.rewind(WireCall { run: state.run, start: state.position, capture: false }, to)
            }
            Layers::Local(_) => Ok(()),
        }
    }
}

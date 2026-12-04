// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The Inkling body as layer stages (inkling-body P6, D52 to D54). A stage
//! is cut only before the loop and after it, so the loop's passes never
//! cross a device. A read carries the running state and the saved block
//! inputs forward, plus, when drafting, the states the draft head reads;
//! the last stage answers with every row's final-norm output.
//!
//! On the wire (protocol v2, D53) a pass is the tensors `hidden` (or
//! `output` from the last stage), then each `saved`, then each `captured`,
//! all `[tokens, hidden]`.

mod served;

pub use served::{InklingStage, LocalStages};

use burn::tensor::{Device, Tensor};

use super::InklingConfig;
use crate::infer::InferError;
use crate::infer::decoder::stage::{HIDDEN, LayerRange, NamedTensor, WireCall, WireLimits, decode_tensors, encode_tensors};

/// The last stage's final-norm output.
pub const OUTPUT: &str = "output";
/// A block's saved input.
pub const SAVED: &str = "saved";
/// A state the draft head reads.
pub const CAPTURED: &str = "captured";

/// One read's worth of what crosses a cut, each `[tokens, hidden]`.
#[derive(Clone, Debug)]
pub struct StagePass {
    /// The running state; after the last stage, the final-norm output.
    pub hidden: Tensor<2>,
    /// The inputs of the layers that opened a block so far, in order.
    pub saved: Vec<Tensor<2>>,
    /// The states before the visits the draft head reads, so far, in order.
    pub captured: Vec<Tensor<2>>,
    /// Whether the last layer has run and `hidden` is the output.
    pub finished: bool,
}

/// The body's layers, all of them once, in stages a host runs. The body
/// calls it from its own thread, one read or rewind at a time.
pub trait InklingStages: std::fmt::Debug + Send + Sync {
    /// Read `pass` (`finished` false, nothing saved or captured) through
    /// every stage, starting at `call.start`; a start of 0 begins run
    /// `call.run` in every stage.
    fn forward(&self, call: WireCall, pass: StagePass) -> Result<StagePass, InferError>;
    /// Drop every stage's positions after `to`; `call.start` is the end.
    fn rewind(&self, call: WireCall, to: usize) -> Result<(), InferError>;
}

/// Where a stage may begin or end: the model's ends and the loop's (D52).
pub fn stage_cuts(config: &InklingConfig) -> [usize; 4] {
    let text = &config.text_config;
    [0, text.loop_config.core_start, text.loop_config.core_end, text.num_hidden_layers]
}

/// Refuse a range that is empty or cuts anywhere but [`stage_cuts`].
pub fn validate_range(config: &InklingConfig, range: LayerRange) -> Result<(), InferError> {
    let cuts = stage_cuts(config);
    range.validate(config.text_config.num_hidden_layers)?;
    if !cuts.contains(&range.first) || !cuts.contains(&range.end) {
        return Err(InferError::InvalidConfig(format!(
            "inkling: a stage is cut only at layers {cuts:?}, not {}..{}",
            range.first, range.end
        )));
    }
    Ok(())
}

/// Most tensors one pass holds: the state, a saved input per block and the
/// captured states.
fn max_tensors(config: &InklingConfig) -> usize {
    let text = &config.text_config;
    let captured = config.mtp_config.as_ref().map_or(0, |head| head.captured_visits().len());
    1 + text.num_hidden_layers.div_ceil(text.n_layers_per_attn_res_block) + captured
}

/// `pass` as a v2 frame of at most `limit` bytes.
pub fn encode_pass(pass: StagePass, limit: usize) -> Result<Vec<u8>, InferError> {
    let first = if pass.finished { OUTPUT } else { HIDDEN };
    let mut list = vec![NamedTensor::of(first, pass.hidden)?];
    for t in pass.saved {
        list.push(NamedTensor::of(SAVED, t)?);
    }
    for t in pass.captured {
        list.push(NamedTensor::of(CAPTURED, t)?);
    }
    encode_tensors(&list, limit)
}

/// A v2 frame as a pass on `device`: its first tensor the state or the
/// output, then saved inputs, then captured states, every one `[tokens,
/// hidden]` with `tokens` at most `max_tokens`.
pub fn decode_pass(
    bytes: &[u8],
    config: &InklingConfig,
    max_tokens: usize,
    limit: usize,
    device: &Device,
) -> Result<StagePass, InferError> {
    let limits = WireLimits { names: &[HIDDEN, OUTPUT, SAVED, CAPTURED], max_tensors: max_tensors(config), max_bytes: limit };
    let mut list = decode_tensors(bytes, limits)?.into_iter();
    let first = list.next().expect("a frame holds a tensor");
    let width = config.text_config.hidden_size;
    let tokens = match first.shape.as_slice() {
        &[tokens, w] if w == width && tokens <= max_tokens => tokens,
        _ => return Err(InferError::InvalidRequest("inkling stage: pass shape".into())),
    };
    let finished = match first.name.as_str() {
        OUTPUT => true,
        HIDDEN => false,
        _ => return Err(InferError::InvalidRequest("inkling stage: a pass opens with its state".into())),
    };
    let mut pass = StagePass { hidden: first.tensor(device)?, saved: Vec::new(), captured: Vec::new(), finished };
    for t in list {
        if t.shape != [tokens, width] {
            return Err(InferError::InvalidRequest("inkling stage: pass shape".into()));
        }
        match t.name.as_str() {
            SAVED if pass.captured.is_empty() && !finished => pass.saved.push(t.tensor(device)?),
            CAPTURED => pass.captured.push(t.tensor(device)?),
            _ => return Err(InferError::InvalidRequest("inkling stage: pass order".into())),
        }
    }
    Ok(pass)
}

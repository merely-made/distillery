// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Inkling 2 Mini, a second decoder body (inkling-body plan). So far: the
//! config, the checkpoint's tensor directory and its weights read to `f32`,
//! and the text decoder's forward pass in f32 behind [`Body`]. The vision
//! tower and the multi-token prediction head are not read.
//!
//! [`Body`]: crate::infer::decoder::Body
//!
//! The computation and the checkpoint's layout are those of the reference in
//! huggingface/transformers (`models/inkling2_loop`, Apache-2.0), read at
//! commit `d1ef0a3f`. The code is this crate's own.

pub mod checkpoint;
pub mod config;
mod experts;
mod held;
mod model;
mod names;
mod ops;
#[doc(hidden)]
pub mod probe;
mod provider;
pub mod quant;
mod stored;
mod weights;

pub use checkpoint::{Checkpoint, Expert};
pub use config::{InklingConfig, LoopConfig, TextConfig, VisionConfig};
pub use experts::ExpertHold;
pub use held::OrdinaryHold;
pub use model::{InklingModel, InklingSettings, InklingState};
pub use names::ExpertFormat;
#[cfg(feature = "chat-template")]
pub use provider::chat_template;
pub use provider::open_provider;
#[doc(hidden)]
pub use stored::direct_data;

use crate::infer::InferError;

fn bad_config(detail: impl std::fmt::Display) -> InferError {
    InferError::InvalidConfig(format!("inkling: {detail}"))
}

fn bad_weights(detail: impl std::fmt::Display) -> InferError {
    InferError::InvalidWeights(format!("inkling: {detail}"))
}

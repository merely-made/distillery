// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Speech to timed words.
//!
//! The Parakeet TDT port (audio plan A2) lands here. Until it does, this module
//! holds only the names it shares with the rest of `esp::audio`. It depends on
//! nothing in `separation`.

pub use burn::prelude::Device;

pub use crate::audio::weights::{Weights, WeightsError};
pub use crate::audio::{Cancelled, ModelFile};

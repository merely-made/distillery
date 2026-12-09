// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! HTDemucs (audio plan A3): the separation model for a host without a GPU.
//!
//! Not ported yet. [`load`](super::load) reaches this module through
//! `load_boxed`, which refuses until the port replaces its body.

use super::{Device, LoadError, ModelFile, Precision, SeparationModel};

/// The loader's arm for [`Architecture::HtDemucs`](super::Architecture).
pub(super) fn load_boxed(
    files: &[ModelFile<'_>],
    precision: Precision,
    device: &Device,
) -> Result<Box<dyn SeparationModel>, LoadError> {
    let _ = (files, precision, device);
    Err(LoadError::Invalid("HTDemucs is not ported yet".into()))
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Parity tests for `esp::audio::separation::htdemucs` (audio plan A3). Until the
//! port lands, this pins the seam it fills: the loader already routes HTDemucs to
//! the child module.

use esp::audio::separation::{Architecture, Device, LoadError, Precision, load};

/// A3 replaces this case: the stub refuses whatever it is given.
#[test]
fn the_loader_reaches_the_htdemucs_module() {
    assert!(Architecture::HtDemucs.is_built());
    let result = load(
        Architecture::HtDemucs,
        &[],
        Precision::Full,
        &Device::flex(),
    );
    assert!(matches!(result, Err(LoadError::Invalid(_))));
}

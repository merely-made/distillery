// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Which keys a read's tokens reach in the text decoder's attention.

use burn::tensor::{Bool, Device, Int, Tensor, TensorData};

/// Which keys each new token reaches, for one kind of layer.
pub(super) struct Reach {
    /// The backward distance, held inside the bias table: `[1, tokens, keys]`.
    pub distance: Tensor<3, Int>,
    /// Outside the bias table.
    pub unbiased: Tensor<3, Bool>,
    /// Ahead of the token, or behind the window.
    pub hidden: Tensor<3, Bool>,
}

impl Reach {
    pub(super) fn new(position: usize, tokens: usize, keys: usize, extent: usize, window: Option<usize>, device: &Device) -> Self {
        let first_key = (position + tokens - keys) as i64;
        let count = tokens * keys;
        let (mut distance, mut unbiased, mut hidden) =
            (Vec::with_capacity(count), Vec::with_capacity(count), Vec::with_capacity(count));
        for token in 0..tokens {
            for key in 0..keys {
                let back = (position + token) as i64 - (first_key + key as i64);
                distance.push(back.clamp(0, extent as i64 - 1));
                unbiased.push(back < 0 || back >= extent as i64);
                hidden.push(back < 0 || window.is_some_and(|window| back >= window as i64));
            }
        }
        let shape = [1, tokens, keys];
        Self {
            distance: Tensor::from_data(TensorData::new(distance, shape), device),
            unbiased: Tensor::from_data(TensorData::new(unbiased, shape), device),
            hidden: Tensor::from_data(TensorData::new(hidden, shape), device),
        }
    }
}

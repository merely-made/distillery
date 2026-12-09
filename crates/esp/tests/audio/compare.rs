// Copyright 2026 The Watershed contributors; changes copyright 2026 Mark Alan Boykin
// Ported from Watershed (https://github.com/edarbieto/watershed, 1046832), MIT OR
// Apache-2.0, taken under MIT; src/audio/separation/NOTICE.md carries its notices.
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Number comparison shared by the audio parity tests. `values`, `floats` and
//! `error` came with the BS-RoFormer port.

// Each test crate that includes this file uses a different subset.
#![allow(dead_code)]

use anyhow::{Context, Result, ensure};
use burn::prelude::*;
use burn::tensor::DType;
use safetensors::SafeTensors;

/// A tensor of a reference dump as f32 values and its shape.
pub fn values(dump: &SafeTensors, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let view = dump.tensor(name).with_context(|| name.to_string())?;
    ensure!(
        view.dtype() == safetensors::Dtype::F32,
        "{name} is {:?}, not F32",
        view.dtype()
    );
    let values = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok((values, view.shape().to_vec()))
}

pub fn floats<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .cast(DType::F32)
        .into_data()
        .try_to_vec()
        .expect("cast to f32")
}

pub fn rms(values: &[f32]) -> f64 {
    let energy: f64 = values.iter().map(|v| (*v as f64).powi(2)).sum();
    (energy / values.len() as f64).sqrt()
}

/// RMS error relative to the reference's RMS.
///
/// # Panics
///
/// If the two differ in length: `zip` would stop at the shorter one and compare a
/// truncated result over fewer values against the whole reference's energy, so a
/// short result would score better than a full one.
pub fn error(got: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(got.len(), reference.len(), "lengths differ");
    let energy: f64 = reference.iter().map(|v| (*v as f64).powi(2)).sum();
    let error: f64 = got
        .iter()
        .zip(reference)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    (error / energy).sqrt()
}

/// RMS of the difference over `scale`: for a reference too quiet to divide by.
///
/// # Panics
///
/// If the two differ in length.
pub fn error_against(got: &[f32], reference: &[f32], scale: f64) -> f64 {
    assert_eq!(got.len(), reference.len(), "lengths differ");
    let error: f64 = got
        .iter()
        .zip(reference)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    (error / got.len() as f64).sqrt() / scale
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Parity tests for `esp::audio::transcription` (audio plan A2). Until the port
//! lands, these cases pin what it stands on: the shared weight reader and
//! `Cancelled` work with the `audio-transcription` feature alone.

use burn::tensor::DType;
use esp::audio::transcription::{Cancelled, Device, Weights, WeightsError};
use esp::audio::weights::{Source, TensorSource};

/// Tensors named as Parakeet's toy fixture names them: the model's under `model.`.
struct Toy;

impl TensorSource for Toy {
    fn names(&self) -> Vec<String> {
        vec!["io.x".into(), "model.encoder.w".into()]
    }

    fn has(&self, name: &str) -> bool {
        self.names().iter().any(|known| known == name)
    }

    fn read(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), WeightsError> {
        match name {
            "model.encoder.w" => Ok((vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], vec![2, 3])),
            "io.x" => Ok((vec![7.0], vec![1])),
            _ => Err(WeightsError::Missing(name.into())),
        }
    }
}

#[test]
fn a_prefixed_source_loads_tensors_by_name() {
    let weights = Weights::from_source(Box::new(Toy)).with_prefix("model.");
    assert_eq!(weights.names(), ["encoder.w"]);
    assert!(weights.has("encoder.w") && !weights.has("x"));

    let device = Device::flex();
    let source = Source {
        weights: &weights,
        device: &device,
        dtype: DType::F32,
    };
    let tensor = source.tensor::<2>("encoder.w").expect("present");
    assert_eq!(tensor.dims(), [2, 3]);
    assert!(matches!(
        source.tensor::<1>("encoder.w"),
        Err(WeightsError::Shape { .. })
    ));
    match weights.read("absent") {
        Err(WeightsError::Missing(name)) => assert_eq!(name, "model.absent"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn transcription_shares_the_audio_types() {
    let cancelled: esp::audio::Cancelled = Cancelled;
    assert_eq!(cancelled.to_string(), "cancelled");
}

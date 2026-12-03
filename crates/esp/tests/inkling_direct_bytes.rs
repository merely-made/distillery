// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Holds esp's direct byte layout for stored experts to Burn's: for random
//! inputs at the checkpoint's real shapes, `direct_data` must equal, bit for
//! bit, what `TensorData::quantized` makes from one byte a value. If Burn
//! changes how it packs, these fail. No checkpoint is needed.
//!
//! `cargo test -p esp --features inkling,decoder-flex --test inkling_direct_bytes`

use burn::tensor::TensorData;
use burn::tensor::quantization::{QuantScheme, QuantStore, QuantValue, ScaleDtype};
use esp::infer::inkling::checkpoint::StoredMatrix;
use esp::infer::inkling::quant::e4m3;
use esp::infer::inkling::{ExpertFormat, direct_data};

const HIDDEN: usize = 2304;
const INTER: usize = 1152;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn bytes(&mut self, count: usize, valid: impl Fn(u8) -> u8) -> Vec<u8> {
        (0..count).map(|_| valid((self.next() >> 24) as u8)).collect()
    }
}

fn nvfp4() -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::E2M1)
        .with_store(QuantStore::PackedU32(0))
        .per_block([16], ScaleDtype::UE4M3)
        .per_tensor(ScaleDtype::F32)
}

fn mxfp8() -> QuantScheme {
    QuantScheme::default()
        .with_value(QuantValue::E4M3)
        .with_store(QuantStore::PackedU32(0))
        .per_block([32], ScaleDtype::UE8M0)
}

/// Rows stored alternating, as every gate row then every up row.
fn regroup(bytes: &[u8], rows: usize) -> Vec<u8> {
    let row_bytes = bytes.len() / rows;
    let mut out = Vec::new();
    for parity in 0..2 {
        for row in (parity..rows).step_by(2) {
            out.extend_from_slice(&bytes[row * row_bytes..][..row_bytes]);
        }
    }
    out
}

/// The old path: one byte a value through Burn's own constructor.
fn through_burn(s: &StoredMatrix, rows: usize, cols: usize, nvfp: bool, regrouped: bool) -> TensorData {
    let (codes, scales) =
        if regrouped { (regroup(&s.codes, rows), regroup(&s.scales, rows)) } else { (s.codes.clone(), s.scales.clone()) };
    if nvfp {
        let values: Vec<i8> = codes.iter().flat_map(|b| [(b & 0xF) as i8, (b >> 4) as i8]).collect();
        let scales: Vec<f32> = scales.iter().map(|&b| e4m3(b)).collect();
        TensorData::quantized::<i8, _>(values, [rows, cols], nvfp4(), &scales, s.factor)
    } else {
        let values: Vec<i8> = codes.iter().map(|&b| b as i8).collect();
        let power = |b: u8| f32::from_bits(if b == 0 { 1 << 22 } else { u32::from(b) << 23 });
        let scales: Vec<f32> = scales.iter().map(|&b| power(b)).collect();
        TensorData::quantized::<i8, _>(values, [rows, cols], mxfp8(), &scales, None)
    }
}

fn random(rng: &mut Rng, rows: usize, cols: usize, nvfp: bool) -> StoredMatrix {
    let values = rows * cols;
    if nvfp {
        StoredMatrix {
            codes: rng.bytes(values / 2, |b| b),
            // Positive, finite e4m3 block scales, as the file holds.
            scales: rng.bytes(values / 16, |b| (b & 0x7F).min(0x7E)),
            factor: Some(f32::from_bits(0x3A00_0000 + (rng.next() >> 40) as u32)),
        }
    } else {
        StoredMatrix {
            codes: rng.bytes(values, |b| if b & 0x7F == 0x7F { b & 0x80 } else { b }),
            // A power-of-two byte, never the reserved 255.
            scales: rng.bytes(values / 32, |b| b.min(254)),
            factor: None,
        }
    }
}

fn same(direct: &TensorData, burn: &TensorData, what: &str) {
    assert_eq!(direct.shape(), burn.shape(), "{what}: shape");
    assert_eq!(direct.dtype(), burn.dtype(), "{what}: dtype");
    assert_eq!(direct.as_bytes().len(), burn.as_bytes().len(), "{what}: length");
    let at = direct.as_bytes().iter().zip(burn.as_bytes()).position(|(a, b)| a != b);
    assert!(at.is_none(), "{what}: first byte that differs is {at:?}");
}

#[test]
fn direct_bytes_equal_burns_at_the_real_shapes() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for (format, nvfp) in [(ExpertFormat::Nvfp4, true), (ExpertFormat::Mxfp8, false)] {
        // w13 (regrouped) and w2, as the checkpoint shapes them.
        for (rows, cols, regrouped) in [(2 * INTER, HIDDEN, true), (HIDDEN, INTER, false)] {
            let matrix = random(&mut rng, rows, cols, nvfp);
            let direct = direct_data(&matrix, rows, cols, format, regrouped).unwrap();
            same(&direct, &through_burn(&matrix, rows, cols, nvfp, regrouped), &format!("{format:?} {rows}x{cols}"));
        }
    }
}

/// Every scale byte the file could hold must round trip through Burn's
/// encoding unchanged, since the direct path copies the file's byte.
#[test]
fn every_scale_byte_survives_burns_encoding() {
    for (format, nvfp) in [(ExpertFormat::Nvfp4, true), (ExpertFormat::Mxfp8, false)] {
        let (rows, cols) = (8, 64);
        let blocks = rows * cols / if nvfp { 16 } else { 32 };
        let mut rng = Rng(7);
        let mut matrix = random(&mut rng, rows, cols, nvfp);
        let valid = |b: u8| if nvfp { b & 0x80 == 0 && b != 0x7F } else { b != 255 };
        for byte in (0..=255u8).filter(|&b| valid(b)) {
            matrix.scales = vec![byte; blocks];
            let direct = direct_data(&matrix, rows, cols, format, false).unwrap();
            same(&direct, &through_burn(&matrix, rows, cols, nvfp, false), &format!("{format:?} scale byte {byte:#04x}"));
        }
    }
}

#[test]
fn a_matrix_of_the_wrong_size_is_refused() {
    let matrix = StoredMatrix { codes: vec![0; 10], scales: vec![0; 1], factor: Some(1.0) };
    assert!(direct_data(&matrix, 2, 32, ExpertFormat::Nvfp4, false).is_err());
    assert!(direct_data(&matrix, 2, 20, ExpertFormat::Nvfp4, false).is_err());
}

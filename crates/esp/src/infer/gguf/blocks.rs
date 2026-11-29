// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! GGUF tensor blocks decoded to `f32`. The layouts are those of llama.cpp
//! (`ggml-quants.c`, MIT), a fact of the format; the code is this crate's own.

use half::{bf16, f16};

use super::TensorType;

fn scale(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

/// Decode whole blocks of `kind`. The caller has checked `raw` is whole blocks.
pub(super) fn decode(kind: TensorType, raw: &[u8]) -> Vec<f32> {
    let (values, bytes) = kind.block();
    let mut out = Vec::with_capacity(raw.len() / bytes as usize * values as usize);
    for block in raw.chunks_exact(bytes as usize) {
        match kind {
            TensorType::F32 => {
                out.push(f32::from_le_bytes([block[0], block[1], block[2], block[3]]))
            }
            TensorType::F16 => out.push(scale(block)),
            TensorType::Bf16 => out.push(bf16::from_le_bytes([block[0], block[1]]).to_f32()),
            TensorType::Q8_0 => {
                let d = scale(block);
                out.extend(block[2..].iter().map(|&q| d * f32::from(q as i8)));
            }
            TensorType::Q4_0 => q4_0(block, &mut out),
            TensorType::Q4K => q4_k(block, &mut out),
            TensorType::Q5K => q5_k(block, &mut out),
            TensorType::Q6K => q6_k(block, &mut out),
        }
    }
    out
}

/// A scale and 16 bytes: low nibbles are values 0..16, high nibbles 16..32,
/// each offset by 8.
fn q4_0(block: &[u8], out: &mut Vec<f32>) {
    let d = scale(block);
    let nibbles = &block[2..18];
    out.extend(nibbles.iter().map(|&b| d * (f32::from(b & 0xF) - 8.0)));
    out.extend(nibbles.iter().map(|&b| d * (f32::from(b >> 4) - 8.0)));
}

/// The 6-bit scale and minimum of sub-block `j`, from 12 packed bytes.
fn scale_min(packed: &[u8], j: usize) -> (f32, f32) {
    let (s, m) = if j < 4 {
        (packed[j] & 63, packed[j + 4] & 63)
    } else {
        (
            (packed[j + 4] & 0xF) | ((packed[j - 4] >> 6) << 4),
            (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4),
        )
    };
    (f32::from(s), f32::from(m))
}

/// Scale, minimum scale, 12 bytes of sub-block scales and minimums, then 128
/// bytes of nibbles: eight sub-blocks of 32, value = d·s·q − dmin·m.
fn q4_k(block: &[u8], out: &mut Vec<f32>) {
    let (d, dmin) = (scale(block), scale(&block[2..]));
    let (packed, qs) = (&block[4..16], &block[16..144]);
    for (pair, quants) in qs.chunks_exact(32).enumerate() {
        for (half, shift) in [(0, 0), (1, 4)] {
            let (s, m) = scale_min(packed, 2 * pair + half);
            out.extend(
                quants
                    .iter()
                    .map(|&q| d * s * f32::from((q >> shift) & 0xF) - dmin * m),
            );
        }
    }
}

/// As [`q4_k`] with a fifth bit per value in 32 bytes ahead of the nibbles;
/// sub-block `j` takes bit `j` of each.
fn q5_k(block: &[u8], out: &mut Vec<f32>) {
    let (d, dmin) = (scale(block), scale(&block[2..]));
    let (packed, high, qs) = (&block[4..16], &block[16..48], &block[48..176]);
    for (pair, quants) in qs.chunks_exact(32).enumerate() {
        for (half, shift) in [(0, 0), (1, 4)] {
            let j = 2 * pair + half;
            let (s, m) = scale_min(packed, j);
            out.extend(quants.iter().zip(high).map(|(&q, &h)| {
                let value = ((q >> shift) & 0xF) | (((h >> j) & 1) << 4);
                d * s * f32::from(value) - dmin * m
            }));
        }
    }
}

/// 128 bytes of low nibbles, 64 bytes of high bit pairs, 16 signed scales and
/// a scale: two halves of 128 values, each four runs of 32, value offset by 32.
fn q6_k(block: &[u8], out: &mut Vec<f32>) {
    let d = scale(&block[208..]);
    for half in 0..2 {
        let low = &block[64 * half..64 * half + 64];
        let high = &block[128 + 32 * half..128 + 32 * half + 32];
        let scales = &block[192 + 8 * half..192 + 8 * half + 8];
        for run in 0..4 {
            // Runs 0 and 2 read the first 32 low bytes, runs 1 and 3 the
            // next 32; runs 2 and 3 take the high nibble.
            let (bytes, shift) = (&low[32 * (run % 2)..][..32], 4 * (run / 2));
            for (l, (&q, &h)) in bytes.iter().zip(high).enumerate() {
                let value = ((q >> shift) & 0xF) | (((h >> (2 * run)) & 3) << 4);
                let s = f32::from(scales[2 * run + l / 16] as i8);
                out.push(d * s * (f32::from(value) - 32.0));
            }
        }
    }
}

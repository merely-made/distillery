// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

use std::io::Cursor;

use half::f16;

use super::blocks::decode;
use super::*;

fn string(out: &mut Vec<u8>, text: &str) {
    out.extend((text.len() as u64).to_le_bytes());
    out.extend(text.as_bytes());
}

/// A file with one metadata string and the given tensors:
/// `(name, dims, type id, relative offset, data)`.
fn file(tensors: &[(&str, &[u64], u32, u64, Vec<u8>)]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    out.extend(1u64.to_le_bytes());
    string(&mut out, "general.architecture");
    out.extend(8u32.to_le_bytes());
    string(&mut out, "qwen3");
    for (name, dims, kind, offset, _) in tensors {
        string(&mut out, name);
        out.extend((dims.len() as u32).to_le_bytes());
        for d in *dims {
            out.extend(d.to_le_bytes());
        }
        out.extend(kind.to_le_bytes());
        out.extend(offset.to_le_bytes());
    }
    let start = out.len().next_multiple_of(32);
    for (_, _, _, offset, data) in tensors {
        out.resize(start + *offset as usize, 0);
        out.extend(data);
    }
    out
}

fn q8_block(d: f32, quants: [i8; 32]) -> Vec<u8> {
    let mut block = f16::from_f32(d).to_le_bytes().to_vec();
    block.extend(quants.map(|q| q as u8));
    block
}

fn refusal(bytes: Vec<u8>) -> String {
    match Gguf::open(Cursor::new(bytes)) {
        Ok(_) => panic!("accepted"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn a_file_parses_and_its_tensors_decode() {
    let floats: Vec<u8> = [1.5f32, -2.0, 0.25, 8.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut quants = [0i8; 32];
    quants[0] = -128;
    quants[31] = 127;
    let bytes = file(&[
        ("a.weight", &[2, 2], 0, 0, floats),
        ("b.weight", &[32], 8, 32, q8_block(0.5, quants)),
    ]);
    let mut gguf = Gguf::open(Cursor::new(bytes)).unwrap();
    assert_eq!(gguf.version(), 3);
    assert_eq!(
        gguf.metadata()["general.architecture"].as_str(),
        Some("qwen3")
    );
    assert_eq!(gguf.tensors()["b.weight"].kind, TensorType::Q8_0);
    assert_eq!(
        gguf.read_f32("a.weight", 1 << 20).unwrap(),
        [1.5, -2.0, 0.25, 8.0]
    );
    let b = gguf.read_f32("b.weight", 1 << 20).unwrap();
    assert_eq!((b[0], b[1], b[31]), (-64.0, 0.0, 63.5));
    assert!(gguf.read_f32("b.weight", 33).is_err(), "over the byte limit");
    assert!(gguf.read_f32("c.weight", 1 << 20).is_err());
}

#[test]
fn malformed_files_are_refused() {
    let good = file(&[("a", &[1], 0, 0, vec![0; 4])]);

    let mut magic = good.clone();
    magic[0] = b'X';
    assert!(refusal(magic).contains("not a GGUF file"));

    let mut version = good.clone();
    version[4] = 9;
    assert!(refusal(version).contains("gguf version 9"));

    // A metadata count the file cannot hold.
    let mut count = good.clone();
    count[16..24].copy_from_slice(&(1u64 << 19).to_le_bytes());
    refusal(count);

    // A string length the file cannot hold: no allocation, a refusal.
    let mut length = good.clone();
    length[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(refusal(length).contains("exceeds the file"));

    assert!(refusal(file(&[("a", &[1], 7, 0, vec![0; 4])])).contains("gguf tensor type 7"));
    assert!(refusal(file(&[("a", &[33], 8, 0, vec![0; 68])])).contains("whole blocks"));
    assert!(refusal(file(&[("a", &[4], 0, 0, vec![0; 8])])).contains("outside the file"));
    assert!(refusal(file(&[("a", &[1], 0, 8, vec![0; 4])])).contains("misaligned"));
    assert!(
        refusal(file(&[
            ("a", &[1], 0, 0, vec![0; 4]),
            ("a", &[1], 0, 32, vec![0; 4])
        ]))
        .contains("appears twice")
    );
    assert!(refusal(file(&[("a", &[1, 1, 1, 1, 1], 0, 0, vec![0; 4])])).contains("5 dimensions"));
    assert!(refusal(file(&[("a", &[u64::MAX, 2], 0, 0, vec![0; 4])])).contains("whole blocks"));
}

#[test]
fn q4_0_puts_low_nibbles_first() {
    let mut block = f16::from_f32(2.0).to_le_bytes().to_vec();
    // Byte j: low nibble j, high nibble 15 - j.
    block.extend((0u8..16).map(|j| j | ((15 - j) << 4)));
    let out = decode(TensorType::Q4_0, &block);
    assert_eq!(out.len(), 32);
    assert_eq!((out[0], out[15]), (-16.0, 14.0), "values 0..16: low nibbles");
    assert_eq!((out[16], out[31]), (14.0, -16.0), "values 16..32: high");
}

/// Pack eight 6-bit scales and eight 6-bit minimums as llama.cpp does.
fn pack_scales(scales: [u8; 8], mins: [u8; 8]) -> [u8; 12] {
    let mut packed = [0u8; 12];
    for j in 0..4 {
        packed[j] = scales[j] | ((scales[j + 4] >> 4) << 6);
        packed[j + 4] = mins[j] | ((mins[j + 4] >> 4) << 6);
        packed[j + 8] = (scales[j + 4] & 0xF) | ((mins[j + 4] & 0xF) << 4);
    }
    packed
}

const SCALES: [u8; 8] = [1, 2, 3, 4, 17, 34, 51, 63];
const MINS: [u8; 8] = [0, 5, 9, 13, 20, 40, 60, 63];

#[test]
fn q4_k_reads_each_sub_block_with_its_own_scale_and_minimum() {
    let mut block = f16::from_f32(0.5).to_le_bytes().to_vec();
    block.extend(f16::from_f32(0.25).to_le_bytes());
    block.extend(pack_scales(SCALES, MINS));
    // Value i of sub-block j is the nibble (i + j) % 16.
    for pair in 0..4 {
        block.extend((0..32).map(|i| {
            (((i + 2 * pair) % 16) | (((i + 2 * pair + 1) % 16) << 4)) as u8
        }));
    }
    let out = decode(TensorType::Q4K, &block);
    assert_eq!(out.len(), 256);
    for j in 0..8 {
        for i in [0usize, 7, 31] {
            let q = ((i + j) % 16) as f32;
            let expected = 0.5 * f32::from(SCALES[j]) * q - 0.25 * f32::from(MINS[j]);
            assert_eq!(out[32 * j + i], expected, "sub-block {j} value {i}");
        }
    }
}

#[test]
fn q5_k_takes_the_fifth_bit_of_sub_block_j_from_bit_j() {
    let mut block = f16::from_f32(0.5).to_le_bytes().to_vec();
    block.extend(f16::from_f32(0.25).to_le_bytes());
    block.extend(pack_scales(SCALES, MINS));
    // Value i of sub-block j is (i + 3 j) % 32.
    let value = |j: usize, i: usize| ((i + 3 * j) % 32) as u8;
    block.extend((0..32).map(|i| (0..8).fold(0u8, |bits, j| bits | ((value(j, i) >> 4) << j))));
    for pair in 0..4 {
        block.extend((0..32).map(|i| {
            (value(2 * pair, i) & 0xF) | ((value(2 * pair + 1, i) & 0xF) << 4)
        }));
    }
    let out = decode(TensorType::Q5K, &block);
    assert_eq!(out.len(), 256);
    for j in 0..8 {
        for i in [0usize, 13, 31] {
            let expected =
                0.5 * f32::from(SCALES[j]) * f32::from(value(j, i)) - 0.25 * f32::from(MINS[j]);
            assert_eq!(out[32 * j + i], expected, "sub-block {j} value {i}");
        }
    }
}

#[test]
fn q6_k_reads_four_runs_per_half_with_sixteen_scales() {
    // Value n of the block is the 6-bit quant (n * 7) % 64, scale n / 16.
    let quant = |n: usize| ((n * 7) % 64) as u8;
    let scales: [i8; 16] = std::array::from_fn(|s| s as i8 * 3 - 20);
    let mut block = vec![0u8; 210];
    for n in 0..256 {
        let (half, within) = (n / 128, n % 128);
        let (run, l) = (within / 32, within % 32);
        let q = quant(n);
        block[64 * half + 32 * (run % 2) + l] |= (q & 0xF) << (4 * (run / 2));
        block[128 + 32 * half + l] |= (q >> 4) << (2 * run);
    }
    for (s, value) in scales.iter().enumerate() {
        block[192 + s] = *value as u8;
    }
    block[208..].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
    let out = decode(TensorType::Q6K, &block);
    assert_eq!(out.len(), 256);
    for n in [0usize, 15, 16, 31, 32, 100, 127, 128, 200, 255] {
        let expected = 0.125 * f32::from(scales[n / 16]) * (f32::from(quant(n)) - 32.0);
        assert_eq!(out[n], expected, "value {n}");
    }
}

#[test]
fn half_and_brain_floats_widen_exactly() {
    let raw: Vec<u8> = [f16::from_f32(-0.75), f16::from_f32(3.0)]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(decode(TensorType::F16, &raw), [-0.75, 3.0]);
    let raw = half::bf16::from_f32(1.25).to_le_bytes();
    assert_eq!(decode(TensorType::Bf16, &raw), [1.25]);
}

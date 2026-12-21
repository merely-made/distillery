const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
pub const NVFP4_BLOCK: usize = 16;
pub const MXFP8_BLOCK: usize = 32;

fn exp2(n: i32) -> f32 {
    match n {
        128.. => f32::INFINITY,
        -126..=127 => f32::from_bits(((n + 127) as u32) << 23),
        -149..=-127 => f32::from_bits(1 << (n + 149)),
        _ => 0.0,
    }
}

pub fn e4m3(byte: u8) -> f32 {
    let (exponent, mantissa) = (i32::from((byte >> 3) & 0xF), f32::from(byte & 7));
    let magnitude = match (exponent, byte & 0x7F) {
        (_, 0x7F) => f32::NAN,
        (0, _) => mantissa / 8.0 * exp2(-6),
        _ => (1.0 + mantissa / 8.0) * exp2(exponent - 7),
    };
    if byte & 0x80 == 0 { magnitude } else { -magnitude }
}

pub fn nvfp4(codes: &[u8], scales: &[u8], factor: f32) -> Vec<f32> {
    debug_assert_eq!(codes.len() * 2, scales.len() * NVFP4_BLOCK);
    let mut out = Vec::with_capacity(codes.len() * 2);
    for (block, &scale) in codes.chunks_exact(NVFP4_BLOCK / 2).zip(scales) {
        let scale = e4m3(scale);
        for &byte in block {
            out.push(E2M1[usize::from(byte & 0xF)] * scale * factor);
            out.push(E2M1[usize::from(byte >> 4)] * scale * factor);
        }
    }
    out
}

pub fn mxfp8(values: &[u8], scales: &[u8]) -> Vec<f32> {
    debug_assert_eq!(values.len(), scales.len() * MXFP8_BLOCK);
    let mut out = Vec::with_capacity(values.len());
    for (block, &scale) in values.chunks_exact(MXFP8_BLOCK).zip(scales) {
        let scale = exp2(i32::from(scale) - 127);
        out.extend(block.iter().map(|&byte| e4m3(byte) * scale));
    }
    out
}

pub fn gate_rows_then_up_rows(stored: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    debug_assert_eq!(stored.len(), rows * columns);
    let half = rows / 2;
    let mut out = vec![0.0; stored.len()];
    for (row, values) in stored.chunks_exact(columns).enumerate() {
        let target = (row % 2) * half + row / 2;
        out[target * columns..][..columns].copy_from_slice(values);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_reads_normals_subnormals_and_the_missing_infinity() {
        assert_eq!(e4m3(0x00), 0.0);
        assert_eq!(e4m3(0x38), 1.0);
        assert_eq!(e4m3(0x39), 1.125);
        assert_eq!(e4m3(0xB8), -1.0);
        assert_eq!(e4m3(0x01), 2f32.powi(-9), "smallest subnormal");
        assert_eq!(e4m3(0x08), 2f32.powi(-6), "smallest normal");
        assert_eq!(e4m3(0x7E), 448.0, "largest: no infinity in this variant");
        assert!(e4m3(0x7F).is_nan() && e4m3(0xFF).is_nan());
    }

    #[test]
    fn exp2_is_exact_across_the_scale_range() {
        assert_eq!(exp2(0), 1.0);
        assert_eq!(exp2(-127), f32::MIN_POSITIVE / 2.0);
        assert_eq!(exp2(-126), f32::MIN_POSITIVE);
        assert_eq!(exp2(127), 2f32.powi(127));
        assert!(exp2(128).is_infinite());
    }

    #[test]
    fn nvfp4_puts_the_even_element_in_the_low_nibble() {
        let codes: Vec<u8> = (0u8..8).map(|j| j | ((j + 8) << 4)).collect();
        let out = nvfp4(&codes, &[0x40], 0.5);
        assert_eq!(out.len(), 16);
        assert_eq!(&out[..6], [0.0, -0.0, 0.5, -0.5, 1.0, -1.0]);
        assert_eq!(&out[14..], [6.0, -6.0]);
    }

    #[test]
    fn mxfp8_scales_each_block_of_32_by_its_power_of_two() {
        let mut values = vec![0x38u8; 64];
        values[63] = 0xB9;
        let out = mxfp8(&values, &[127, 130]);
        assert_eq!((out[0], out[31]), (1.0, 1.0));
        assert_eq!((out[32], out[63]), (8.0, -9.0));
    }

    #[test]
    fn alternating_rows_become_gate_rows_then_up_rows() {
        let stored = [1.0, 1.5, 10.0, 10.5, 2.0, 2.5, 20.0, 20.5];
        assert_eq!(
            gate_rows_then_up_rows(&stored, 4, 2),
            [1.0, 1.5, 2.0, 2.5, 10.0, 10.5, 20.0, 20.5]
        );
    }
}

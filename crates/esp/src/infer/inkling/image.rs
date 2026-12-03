// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! An image as raw pixels, and the reference's preprocessing of it (inkling-body
//! D24, F22). esp names no image decoder: the caller hands over a width, a
//! height and 8-bit RGB or RGBA bytes, rows top to bottom.
//!
//! The image is never resized. It is padded on the right and below to a whole
//! number of blocks (`patch_size * merge_size` pixels a side), each block is
//! one image token, and the blocks come out in raster order.

use crate::infer::InferError;

/// The reference's checkerboard under a transparent image: squares of this
/// many pixels, alternately [`LIGHT`] and [`DARK`].
const SQUARE: usize = 8;
const LIGHT: u32 = 204;
const DARK: u32 = 153;

/// What the bytes of an [`Image`] hold per pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Red, green, blue.
    Rgb,
    /// Red, green, blue, alpha; the image is laid over a checkerboard.
    Rgba,
}

impl PixelFormat {
    fn channels(self) -> usize {
        match self {
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }
}

/// Raw pixels: `width * height` pixels in rows from the top, each `format`'s
/// bytes in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    width: usize,
    height: usize,
    format: PixelFormat,
    bytes: Vec<u8>,
}

/// An image cut into blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct Blocks {
    /// Blocks down and across.
    pub rows: usize,
    pub columns: usize,
    /// `[rows * columns, block, block, 3]`, row-major, in `[-1, 1]` (the
    /// padding is `-1` on the 0 to 255 scale, so a little under `-1`).
    pub values: Vec<f32>,
}

impl Image {
    /// # Errors
    /// When a side is zero or `bytes` is not `width * height * channels` long.
    pub fn new(width: usize, height: usize, format: PixelFormat, bytes: Vec<u8>) -> Result<Self, InferError> {
        let expected = width.checked_mul(height).and_then(|pixels| pixels.checked_mul(format.channels()));
        if width == 0 || height == 0 || expected != Some(bytes.len()) {
            return Err(InferError::InvalidRequest(format!(
                "inkling: a {width} by {height} {format:?} image takes {expected:?} bytes, not {}",
                bytes.len()
            )));
        }
        Ok(Self { width, height, format, bytes })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn format(&self) -> PixelFormat {
        self.format
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Blocks down and across for blocks of `block` pixels.
    pub fn grid(&self, block: usize) -> (usize, usize) {
        (self.height.div_ceil(block), self.width.div_ceil(block))
    }

    /// Image tokens this image takes.
    pub fn tokens(&self, block: usize) -> usize {
        let (rows, columns) = self.grid(block);
        rows.saturating_mul(columns)
    }

    /// The red, green and blue of the pixel at `(y, x)`, an alpha image laid
    /// over the checkerboard in integer arithmetic as the reference does.
    fn rgb(&self, y: usize, x: usize) -> [u32; 3] {
        let at = (y * self.width + x) * self.format.channels();
        let pixel = &self.bytes[at..at + self.format.channels()];
        match self.format {
            PixelFormat::Rgb => [pixel[0].into(), pixel[1].into(), pixel[2].into()],
            PixelFormat::Rgba => {
                let background = if (y / SQUARE + x / SQUARE).is_multiple_of(2) { LIGHT } else { DARK };
                let alpha = u32::from(pixel[3]);
                [0, 1, 2].map(|c| (u32::from(pixel[c]) * alpha + background * (255 - alpha) + 127) / 255)
            }
        }
    }

    /// The pixel blocks the vision encoder reads, bit for bit what the
    /// reference's image processor makes (`(v - 127.5) / 127.5` in f32).
    #[doc(hidden)]
    pub fn blocks(&self, block: usize) -> Blocks {
        let (rows, columns) = self.grid(block);
        let scale = |value: f32| (value - 127.5) / 127.5;
        let padding = scale(-1.0);
        let mut values = Vec::with_capacity(rows * columns * block * block * 3);
        for block_row in 0..rows {
            for block_column in 0..columns {
                for y in block_row * block..(block_row + 1) * block {
                    for x in block_column * block..(block_column + 1) * block {
                        if y < self.height && x < self.width {
                            values.extend(self.rgb(y, x).map(|v| scale(v as f32)));
                        } else {
                            values.extend([padding; 3]);
                        }
                    }
                }
            }
        }
        Blocks { rows, columns, values }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_byte_count_and_sides_are_checked() {
        assert!(Image::new(2, 2, PixelFormat::Rgb, vec![0; 12]).is_ok());
        assert!(Image::new(2, 2, PixelFormat::Rgba, vec![0; 12]).is_err());
        assert!(Image::new(0, 2, PixelFormat::Rgb, vec![]).is_err());
        assert!(Image::new(usize::MAX, 2, PixelFormat::Rgb, vec![]).is_err());
    }

    #[test]
    fn a_small_image_is_padded_right_and_below_and_blocks_come_in_raster_order() {
        // 3 wide, 1 high, blocks of 2: two blocks, the first full across, the
        // second with one pixel and padding.
        let image = Image::new(3, 1, PixelFormat::Rgb, vec![255, 0, 255, 0, 255, 0, 255, 255, 255]).unwrap();
        let blocks = image.blocks(2);
        assert_eq!((blocks.rows, blocks.columns, blocks.values.len()), (1, 2, 2 * 2 * 2 * 3));
        assert_eq!(&blocks.values[..6], &[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);
        // Row 1 of block 0 is padding.
        assert!(blocks.values[6..12].iter().all(|v| *v < -1.0 && *v > -1.01));
        assert_eq!(&blocks.values[12..15], &[1.0, 1.0, 1.0]);
    }

    #[test]
    fn alpha_lays_the_image_over_the_checkerboard() {
        // Opaque keeps the colour, clear shows the light square, and a pixel in
        // the next square shows the dark one.
        let mut bytes = vec![10, 20, 30, 255, 99, 99, 99, 0];
        bytes.extend([0; 8 * 4 - 8]);
        let mut wide = Image::new(9, 1, PixelFormat::Rgba, vec![0; 9 * 4]).unwrap();
        wide.bytes[..8].copy_from_slice(&bytes[..8]);
        wide.bytes[8 * 4..].copy_from_slice(&[7, 7, 7, 0]);
        assert_eq!(wide.rgb(0, 0), [10, 20, 30]);
        assert_eq!(wide.rgb(0, 1), [204; 3]);
        assert_eq!(wide.rgb(0, 8), [153; 3]);
    }
}

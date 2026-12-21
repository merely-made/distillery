pub use crate::infer::image::{Image, PixelFormat};

const SQUARE: usize = 8;
const LIGHT: u32 = 204;
const DARK: u32 = 153;

#[derive(Clone, Debug, PartialEq)]
pub struct Blocks {
    pub rows: usize,
    pub columns: usize,
    pub values: Vec<f32>,
}

impl Image {
    pub fn grid(&self, block: usize) -> (usize, usize) {
        (self.height().div_ceil(block), self.width().div_ceil(block))
    }

    pub fn tokens(&self, block: usize) -> usize {
        let (rows, columns) = self.grid(block);
        rows.saturating_mul(columns)
    }

    fn rgb(&self, y: usize, x: usize) -> [u32; 3] {
        let channels = self.format().channels();
        let at = (y * self.width() + x) * channels;
        let pixel = &self.bytes()[at..at + channels];
        match self.format() {
            PixelFormat::Rgb => [pixel[0].into(), pixel[1].into(), pixel[2].into()],
            PixelFormat::Rgba => {
                let background = if (y / SQUARE + x / SQUARE).is_multiple_of(2) { LIGHT } else { DARK };
                let alpha = u32::from(pixel[3]);
                [0, 1, 2].map(|c| (u32::from(pixel[c]) * alpha + background * (255 - alpha) + 127) / 255)
            }
        }
    }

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
                        if y < self.height() && x < self.width() {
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
        let image = Image::new(3, 1, PixelFormat::Rgb, vec![255, 0, 255, 0, 255, 0, 255, 255, 255]).unwrap();
        let blocks = image.blocks(2);
        assert_eq!((blocks.rows, blocks.columns, blocks.values.len()), (1, 2, 2 * 2 * 2 * 3));
        assert_eq!(&blocks.values[..6], &[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);
        assert!(blocks.values[6..12].iter().all(|v| *v < -1.0 && *v > -1.01));
        assert_eq!(&blocks.values[12..15], &[1.0, 1.0, 1.0]);
    }

    #[test]
    fn alpha_lays_the_image_over_the_checkerboard() {
        let mut bytes = vec![10, 20, 30, 255, 99, 99, 99, 0];
        bytes.extend([0; 8 * 4 - 8]);
        bytes.extend([7, 7, 7, 0]);
        let wide = Image::new(9, 1, PixelFormat::Rgba, bytes).unwrap();
        assert_eq!(wide.rgb(0, 0), [10, 20, 30]);
        assert_eq!(wide.rgb(0, 1), [204; 3]);
        assert_eq!(wide.rgb(0, 8), [153; 3]);
    }
}

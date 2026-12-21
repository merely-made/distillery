use serde::{Deserialize, Serialize};

use super::InferError;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PixelFormat {
    Rgb,
    Rgba,
}

impl PixelFormat {
    pub fn channels(self) -> usize {
        match self {
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }

    fn tag(self) -> u8 {
        match self {
            Self::Rgb => 0,
            Self::Rgba => 1,
        }
    }
}

const HASH_DOMAIN: &[u8] = b"esp.image.v1\0";

pub fn pixel_hash(width: u32, height: u32, format: PixelFormat, bytes: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(HASH_DOMAIN);
    hasher.update(&width.to_le_bytes());
    hasher.update(&height.to_le_bytes());
    hasher.update(&[format.tag()]);
    hasher.update(bytes);
    *hasher.finalize().as_bytes()
}

#[derive(Clone)]
pub struct Image {
    width: usize,
    height: usize,
    format: PixelFormat,
    hash: [u8; 32],
    bytes: Vec<u8>,
}

impl Image {
    pub fn new(width: usize, height: usize, format: PixelFormat, bytes: Vec<u8>) -> Result<Self, InferError> {
        let expected = width.checked_mul(height).and_then(|pixels| pixels.checked_mul(format.channels()));
        let sides = (u32::try_from(width), u32::try_from(height));
        let (Ok(wide), Ok(high)) = sides else {
            return Err(InferError::InvalidRequest(format!("image: a {width} by {height} image is too large")));
        };
        if width == 0 || height == 0 || expected != Some(bytes.len()) {
            return Err(InferError::InvalidRequest(format!(
                "image: a {width} by {height} {format:?} image takes {expected:?} bytes, not {}",
                bytes.len()
            )));
        }
        let hash = pixel_hash(wide, high, format, &bytes);
        Ok(Self { width, height, format, hash, bytes })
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

    pub fn hash(&self) -> &[u8; 32] {
        &self.hash
    }

    pub fn has_pixels(&self) -> bool {
        !self.bytes.is_empty()
    }

    pub fn with_pixels(&self, bytes: Vec<u8>) -> Result<Self, InferError> {
        let supplied = Self::new(self.width, self.height, self.format, bytes)?;
        if supplied.hash != self.hash {
            return Err(InferError::InvalidRequest(format!(
                "image: the supplied pixels of a {} by {} {:?} image do not match the recorded hash",
                self.width, self.height, self.format
            )));
        }
        Ok(supplied)
    }

    pub fn record(&self) -> Self {
        Self { width: self.width, height: self.height, format: self.format, hash: self.hash, bytes: Vec::new() }
    }

    pub fn clear_pixels(&mut self) {
        use zeroize::Zeroize;
        self.bytes.zeroize();
        self.bytes.clear();
    }
}

impl PartialEq for Image {
    fn eq(&self, other: &Self) -> bool {
        (self.width, self.height, self.format, self.hash) == (other.width, other.height, other.format, other.hash)
    }
}

impl Eq for Image {}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .field("hash", &hex(&self.hash[..6]))
            .field("pixels", &self.has_pixels())
            .finish()
    }
}

impl zeroize::Zeroize for Image {
    fn zeroize(&mut self) {
        self.clear_pixels();
    }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    width: usize,
    height: usize,
    format: PixelFormat,
    hash: String,
}

impl Serialize for Image {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Record { width: self.width, height: self.height, format: self.format, hash: hex(&self.hash) }
            .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Image {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let record = Record::deserialize(deserializer)?;
        let digits = record.hash.as_bytes();
        let valid = digits.len() == 64 && digits.iter().all(|d| matches!(d, b'0'..=b'9' | b'a'..=b'f'));
        if !valid || record.width == 0 || record.height == 0 {
            return Err(D::Error::custom("an image record needs nonzero sides and a 64-digit lowercase hex hash"));
        }
        let mut hash = [0u8; 32];
        for (byte, pair) in hash.iter_mut().zip(digits.chunks(2)) {
            let digit = |d: u8| char::from(d).to_digit(16).unwrap_or(0) as u8;
            *byte = digit(pair[0]) << 4 | digit(pair[1]);
        }
        Ok(Self { width: record.width, height: record.height, format: record.format, hash, bytes: Vec::new() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Image {
        Image::new(2, 1, PixelFormat::Rgb, vec![1, 2, 3, 4, 5, 6]).unwrap()
    }

    #[test]
    fn the_hash_covers_a_fixed_byte_string() {
        let mut bytes = b"esp.image.v1\0".to_vec();
        bytes.extend([2, 0, 0, 0, 1, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(*tiny().hash(), *blake3::hash(&bytes).as_bytes());
        assert_eq!(
            hex(tiny().hash()),
            "d22b5ad69ba60a903a94b9e3ed44ce6c851794a8b8de6d31048c1733faf0226c",
            "the pinned vector"
        );
        let wide = Image::new(1, 2, PixelFormat::Rgb, vec![1, 2, 3, 4, 5, 6]).unwrap();
        assert_ne!(wide.hash(), tiny().hash());
        let alpha = Image::new(3, 1, PixelFormat::Rgba, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]).unwrap();
        let other = Image::new(3, 1, PixelFormat::Rgba, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13]).unwrap();
        assert_ne!(alpha, other);
    }

    #[test]
    fn the_byte_count_and_sides_are_checked() {
        assert!(Image::new(2, 2, PixelFormat::Rgb, vec![0; 12]).is_ok());
        assert!(Image::new(2, 2, PixelFormat::Rgba, vec![0; 12]).is_err());
        assert!(Image::new(0, 2, PixelFormat::Rgb, vec![]).is_err());
        assert!(Image::new(usize::MAX, 2, PixelFormat::Rgb, vec![]).is_err());
    }

    #[test]
    fn a_record_holds_no_pixels_and_equals_its_source() {
        let image = tiny();
        let json = serde_json::to_string(&image).unwrap();
        assert!(!json.contains('['), "{json}");
        let back: Image = serde_json::from_str(&json).unwrap();
        assert_eq!(back, image);
        assert!(!back.has_pixels() && image.has_pixels());
        assert!(back.bytes().is_empty());
        assert!(format!("{image:?}").contains("pixels: true") && !format!("{image:?}").contains("[1, 2"));
    }

    #[test]
    fn pixels_are_supplied_against_the_hash() {
        let record: Image = serde_json::from_str(&serde_json::to_string(&tiny()).unwrap()).unwrap();
        let filled = record.with_pixels(vec![1, 2, 3, 4, 5, 6]).unwrap();
        assert!(filled.has_pixels() && filled == record);
        assert!(record.with_pixels(vec![1, 2, 3, 4, 5, 7]).is_err());
        assert!(record.with_pixels(vec![1, 2, 3]).is_err());
    }

    #[test]
    fn a_bad_record_is_refused() {
        for bad in [
            r#"{"width":0,"height":1,"format":"rgb","hash":"00"}"#,
            r#"{"width":1,"height":1,"format":"rgb","hash":"ZZ"}"#,
            r#"{"width":1,"height":1,"format":"gray","hash":""}"#,
        ] {
            assert!(serde_json::from_str::<Image>(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn clearing_drops_the_pixels() {
        let mut image = tiny();
        image.clear_pixels();
        assert!(!image.has_pixels());
    }
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A prompt's image placeholders, repeated to the tokens each image takes
//! (inkling-body D30).

use super::body::Body;
use crate::infer::InferError;
use crate::infer::image::Image;

/// `ids` with each image placeholder repeated to its image's token count.
/// The prompt names one placeholder per image, in the images' order; a
/// different number is refused. No images leaves `ids` as they are.
///
/// # Errors
/// When the body takes no images or refuses one, the images disagree on the
/// placeholder id, or the prompt's placeholders and the images differ in
/// number.
pub(super) fn expand<M: Body>(model: &M, ids: Vec<u32>, images: &[Image]) -> Result<Vec<u32>, InferError> {
    let Some(first) = images.first() else {
        return Ok(ids);
    };
    let placeholder = model.image_slot(first)?.placeholder;
    let slots = images.iter().map(|image| model.image_slot(image)).collect::<Result<Vec<_>, _>>()?;
    if slots.iter().any(|slot| slot.placeholder != placeholder) {
        return Err(InferError::InvalidRequest("the images disagree on the placeholder id".into()));
    }
    let named = ids.iter().filter(|&&id| id == placeholder).count();
    if named != images.len() {
        return Err(InferError::InvalidRequest(format!(
            "the prompt has {named} image placeholders for {} images",
            images.len()
        )));
    }
    let mut slots = slots.into_iter();
    let mut out = Vec::with_capacity(ids.len());
    for id in ids {
        if id != placeholder {
            out.push(id);
        } else if let Some(slot) = slots.next() {
            out.extend(std::iter::repeat_n(placeholder, slot.tokens));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::body::tests::Counting;
    use super::*;
    use crate::infer::image::PixelFormat;

    fn image() -> Image {
        Image::new(1, 1, PixelFormat::Rgb, vec![0; 3]).unwrap()
    }

    #[test]
    fn a_body_without_images_refuses_one_and_leaves_none_alone() {
        let body = Counting { vocab: 8, eos: vec![] };
        assert_eq!(expand(&body, vec![1, 2], &[]).unwrap(), vec![1, 2]);
        let error = expand(&body, vec![1, 2], &[image()]).unwrap_err();
        assert!(matches!(&error, InferError::Unsupported { feature, .. } if feature == "images"), "{error}");
    }
}

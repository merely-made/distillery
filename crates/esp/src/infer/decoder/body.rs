// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! [`Body`]: what the generation loop and the provider need from a decoder,
//! whatever its forward pass.
//!
//! The shape follows bunsen's `CachedLm` and `StackedLm` traits
//! (zspacelabs/bunsen, Apache-2.0 OR MIT): a decode state the body makes,
//! embedded input read into it, and a rewind to an earlier position. The
//! code here is esp's own.

use burn::tensor::{Device, Int, Tensor};

use crate::infer::InferError;
use crate::infer::image::Image;

/// Where an image goes in a prompt: its placeholder id, and how many times the
/// provider repeats it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSlot {
    pub placeholder: u32,
    pub tokens: usize,
}

/// The refusal of a body that takes no images, as `output_grammar`'s is.
pub fn no_images() -> InferError {
    InferError::Unsupported {
        feature: "images".into(),
        detail: "this model body cannot take images".into(),
    }
}

/// A decoder the generation loop can drive: one row, read left to right.
pub trait Body: Send + Sync {
    /// What the body keeps between reads (a KV cache, and anything beside it).
    type State;

    /// The device the body's weights live on.
    fn device(&self) -> Device;
    /// Width of a scores row.
    fn vocab_size(&self) -> usize;
    /// The most positions a state can hold.
    fn context_window(&self) -> usize;
    /// Ids that end a generation.
    fn eos_token_ids(&self) -> &[u32];

    /// An empty state at position 0.
    fn new_state(&self) -> Self::State;
    /// Positions `state` holds: where the next read starts.
    fn position(&self, state: &Self::State) -> usize;

    /// Token ids `[1, seq]` as input vectors `[1, seq, width]`.
    fn embed(&self, ids: Tensor<2, Int>) -> Tensor<3>;

    /// Read input vectors `[1, seq, width]` into `state` after what it holds.
    /// Returns f32 scores `[1, 1, vocab]` for the token after the last one.
    /// An image or audio frame enters here, beside embedded tokens.
    fn read_embedded(
        &self,
        input: Tensor<3>,
        state: &mut Self::State,
    ) -> Result<Tensor<3>, InferError>;

    /// [`Self::read_embedded`] of [`Self::embed`].
    fn read(&self, ids: Tensor<2, Int>, state: &mut Self::State) -> Result<Tensor<3>, InferError> {
        self.read_embedded(self.embed(ids), state)
    }

    /// How a prompt places `image`: the id of its placeholder and how many
    /// times the placeholder repeats for it. The provider expands each
    /// placeholder the prompt names to this count (inkling-body D30). A body
    /// that cannot take images refuses, which is the default.
    ///
    /// # Errors
    /// [`InferError::Unsupported`] by default; a body's own limits otherwise.
    fn image_slot(&self, _image: &Image) -> Result<ImageSlot, InferError> {
        Err(no_images())
    }

    /// [`Self::read`] of a prompt's ids with its `images` (inkling-body D34).
    /// `ids` hold each image's placeholder already repeated. The default
    /// refuses any image and otherwise reads as [`Self::read`]; a body that
    /// takes images overrides it. Reads of single generated tokens stay on
    /// [`Self::read`].
    ///
    /// # Errors
    /// [`InferError::Unsupported`] (feature `images`) by default when there is
    /// an image.
    fn read_prompt(
        &self,
        ids: Tensor<2, Int>,
        images: &[Image],
        state: &mut Self::State,
    ) -> Result<Tensor<3>, InferError> {
        if !images.is_empty() {
            return Err(no_images());
        }
        self.read(ids, state)
    }

    /// Rewind `state` to `position` or the nearest earlier position it can
    /// reach, and return where it landed. A body that cannot rewind starts
    /// over, which is the default.
    fn rewind(&self, state: &mut Self::State, _position: usize) -> usize {
        *state = self.new_state();
        0
    }

    /// Read `ids` `[1, seq]` into `state` and return a scores row per
    /// position, `[1, seq, vocab]`: row `j` is for the token after `ids[j]`.
    /// The generation loop checks drafted tokens with one such read. The
    /// default reads one id at a time; a body that can, reads them together.
    fn read_rows(&self, ids: Tensor<2, Int>, state: &mut Self::State) -> Result<Tensor<3>, InferError> {
        read_rows_singly(self, ids, state)
    }

    /// Whether [`Self::draft`] can propose tokens now. The provider refuses a
    /// request that asks to draft when this is false (inkling-body D46).
    fn drafts(&self) -> bool {
        false
    }

    /// Propose tokens after `anchor`, the token that follows what `state`
    /// holds and that `state` has not read (inkling-body D42). For each
    /// drafted position in order the body computes that position's scores
    /// row, hands it to `choose`, and conditions the next position on the id
    /// it returns. No tokens, the default, means no drafter: the loop then
    /// reads one token at a time.
    ///
    /// # Errors
    /// The body's own; a refusal ends the generation.
    fn draft(
        &self,
        _state: &Self::State,
        _anchor: u32,
        _choose: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Result<Vec<u32>, InferError> {
        Ok(Vec::new())
    }
}

/// [`Body::read_rows`] as one [`Body::read`] per id.
///
/// # Errors
/// The body's read errors.
pub fn read_rows_singly<M: Body + ?Sized>(
    body: &M,
    ids: Tensor<2, Int>,
    state: &mut M::State,
) -> Result<Tensor<3>, InferError> {
    let [rows, seq] = ids.dims();
    let mut out = Vec::with_capacity(seq);
    for at in 0..seq {
        out.push(body.read(ids.clone().slice([0..rows, at..at + 1]), state)?);
    }
    Ok(Tensor::cat(out, 1))
}

#[cfg(test)]
pub(crate) mod tests {
    use std::ops::ControlFlow;

    use burn::tensor::TensorData;

    use super::super::generate::generate_ids;
    use super::super::model::DecoderModel;
    use super::super::model::tests::det_loaded;
    use super::super::test_support::tiny_config;
    use super::*;

    /// A body with no transformer in it: the next token is the last one plus
    /// one. Its state is only a position, and it keeps the default rewind.
    pub(crate) struct Counting {
        pub vocab: usize,
        pub eos: Vec<u32>,
    }

    impl Body for Counting {
        type State = usize;

        fn device(&self) -> Device {
            Device::flex()
        }
        fn vocab_size(&self) -> usize {
            self.vocab
        }
        fn context_window(&self) -> usize {
            64
        }
        fn eos_token_ids(&self) -> &[u32] {
            &self.eos
        }
        fn new_state(&self) -> usize {
            0
        }
        fn position(&self, state: &usize) -> usize {
            *state
        }
        fn embed(&self, ids: Tensor<2, Int>) -> Tensor<3> {
            let [rows, seq] = ids.dims();
            ids.float().reshape([rows, seq, 1])
        }
        fn read_embedded(
            &self,
            input: Tensor<3>,
            state: &mut usize,
        ) -> Result<Tensor<3>, InferError> {
            let values = input
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|error| InferError::Backend(error.to_string()))?;
            *state += values.len();
            let mut row = vec![0f32; self.vocab];
            row[(values[values.len() - 1] as usize + 1) % self.vocab] = 1.0;
            Ok(Tensor::from_data(
                TensorData::new(row, [1, 1, self.vocab]),
                &self.device(),
            ))
        }
    }

    fn ids(tokens: &[i32], device: &Device) -> Tensor<2, Int> {
        Tensor::from_data(TensorData::new(tokens.to_vec(), [1, tokens.len()]), device)
    }

    fn scores(t: Tensor<3>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn the_generation_loop_drives_a_body_that_is_not_the_llama_one() {
        let body = Counting {
            vocab: 32,
            eos: vec![],
        };
        let out = generate_ids(&body, &[3, 7], 4, &[10], &mut |_| ControlFlow::Continue(()));
        assert_eq!(out, vec![8, 9], "counts up from the last prompt id to eos");
    }

    #[test]
    fn a_body_without_its_own_rewind_starts_over() {
        let body = Counting {
            vocab: 32,
            eos: vec![],
        };
        let mut state = body.new_state();
        body.read(ids(&[1, 2, 3], &body.device()), &mut state)
            .unwrap();
        assert_eq!(body.rewind(&mut state, 2), 0);
        assert_eq!(body.position(&state), 0);
    }

    #[test]
    fn the_llama_body_rewinds_to_a_shared_prefix() {
        let config = tiny_config();
        let dev = Device::flex();
        let model = DecoderModel::from_loaded(config.clone(), det_loaded(&config, &dev), &dev);

        let mut fresh = model.new_state();
        let expected = scores(model.read(ids(&[1, 5, 4, 8], &dev), &mut fresh).unwrap());

        let mut state = model.new_state();
        model.read(ids(&[1, 5, 9, 2, 6], &dev), &mut state).unwrap();
        assert_eq!(
            model.rewind(&mut state, 9),
            5,
            "past the end is where it is"
        );
        assert_eq!(model.rewind(&mut state, 2), 2);
        let rewound = scores(model.read(ids(&[4, 8], &dev), &mut state).unwrap());
        assert_eq!(Body::position(&model, &state), 4);
        assert_eq!(rewound.len(), expected.len());
        let worst = rewound
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            worst < 1e-5,
            "rewound read differs from a fresh one by {worst}"
        );

        assert_eq!(model.rewind(&mut state, 0), 0);
        let again = scores(model.read(ids(&[1, 5, 4, 8], &dev), &mut state).unwrap());
        assert_eq!(again, expected, "a rewind to zero is a fresh state");
    }
}

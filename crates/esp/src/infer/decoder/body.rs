use burn::tensor::{Device, Int, Tensor};

use crate::infer::InferError;
use crate::infer::image::Image;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSlot {
    pub placeholder: u32,
    pub tokens: usize,
}

pub fn no_images() -> InferError {
    InferError::Unsupported {
        feature: "images".into(),
        detail: "this model body cannot take images".into(),
    }
}

pub trait Body: Send + Sync {
    type State;

    fn device(&self) -> Device;
    fn vocab_size(&self) -> usize;
    fn context_window(&self) -> usize;
    fn eos_token_ids(&self) -> &[u32];

    fn new_state(&self) -> Self::State;
    fn position(&self, state: &Self::State) -> usize;

    fn embed(&self, ids: Tensor<2, Int>) -> Tensor<3>;

    fn read_embedded(
        &self,
        input: Tensor<3>,
        state: &mut Self::State,
    ) -> Result<Tensor<3>, InferError>;

    fn read(&self, ids: Tensor<2, Int>, state: &mut Self::State) -> Result<Tensor<3>, InferError> {
        self.read_embedded(self.embed(ids), state)
    }

    fn image_slot(&self, _image: &Image) -> Result<ImageSlot, InferError> {
        Err(no_images())
    }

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

    fn rewind(&self, state: &mut Self::State, _position: usize) -> usize {
        *state = self.new_state();
        0
    }

    fn read_rows(&self, ids: Tensor<2, Int>, state: &mut Self::State) -> Result<Tensor<3>, InferError> {
        read_rows_singly(self, ids, state)
    }

    fn drafts(&self) -> bool {
        false
    }

    fn draft(
        &self,
        _state: &Self::State,
        _anchor: u32,
        _choose: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Result<Vec<u32>, InferError> {
        Ok(Vec::new())
    }
}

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

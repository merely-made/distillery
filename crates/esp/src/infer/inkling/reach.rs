use burn::tensor::{Bool, Device, Int, Tensor, TensorData};

pub(super) struct Reach {
    pub distance: Tensor<3, Int>,
    pub unbiased: Tensor<3, Bool>,
    pub hidden: Tensor<3, Bool>,
}

impl Reach {
    pub(super) fn new(position: usize, tokens: usize, keys: usize, extent: usize, window: Option<usize>, device: &Device) -> Self {
        let first_key = (position + tokens - keys) as i64;
        let count = tokens * keys;
        let (mut distance, mut unbiased, mut hidden) =
            (Vec::with_capacity(count), Vec::with_capacity(count), Vec::with_capacity(count));
        for token in 0..tokens {
            for key in 0..keys {
                let back = (position + token) as i64 - (first_key + key as i64);
                distance.push(back.clamp(0, extent as i64 - 1));
                unbiased.push(back < 0 || back >= extent as i64);
                hidden.push(back < 0 || window.is_some_and(|window| back >= window as i64));
            }
        }
        let shape = [1, tokens, keys];
        Self {
            distance: Tensor::from_data(TensorData::new(distance, shape), device),
            unbiased: Tensor::from_data(TensorData::new(unbiased, shape), device),
            hidden: Tensor::from_data(TensorData::new(hidden, shape), device),
        }
    }
}

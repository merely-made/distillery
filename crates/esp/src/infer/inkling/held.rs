use burn::tensor::{DType, Device, Tensor, TensorData};

use super::bad_weights;
use super::probe::{self, Cat};
use crate::infer::InferError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrdinaryHold {
    F32,
    Half,
}

pub(super) struct Weight {
    tensor: Tensor<2>,
    half: bool,
}

pub(super) fn f16_bytes<'a>(values: impl IntoIterator<Item = &'a f32>, into: &mut Vec<u8>) -> Result<(), InferError> {
    for &value in values {
        let half = half::f16::from_f32(value);
        if !half.is_finite() {
            return Err(bad_weights(format!("{value} does not fit a half float")));
        }
        into.extend_from_slice(&half.to_le_bytes());
    }
    Ok(())
}

impl Weight {
    pub(super) fn new(
        values: Vec<f32>,
        rows: usize,
        columns: usize,
        hold: OrdinaryHold,
        device: &Device,
    ) -> Result<Self, InferError> {
        match hold {
            OrdinaryHold::F32 => {
                let tensor = Tensor::<2>::from_data(TensorData::new(values, [rows, columns]), device);
                Ok(Self { tensor: tensor.swap_dims(0, 1), half: false })
            }
            OrdinaryHold::Half => {
                let mut bytes = Vec::with_capacity(values.len() * 2);
                f16_bytes(&values, &mut bytes)?;
                Self::from_f16_bytes(bytes, rows, columns, device)
            }
        }
    }

    pub(super) fn from_f16_bytes(bytes: Vec<u8>, rows: usize, columns: usize, device: &Device) -> Result<Self, InferError> {
        let data = TensorData::try_from_bytes_vec(bytes, [rows, columns], DType::F16).map_err(bad_weights)?;
        let tensor = Tensor::<2>::from_data(data, (device, DType::F16));
        Ok(Self { tensor: tensor.swap_dims(0, 1), half: true })
    }

    pub(super) fn get(&self) -> Tensor<2> {
        if self.half {
            let _span = probe::span(Cat::Widen);
            probe::widened(self.tensor.shape().num_elements());
            self.tensor.clone().cast(DType::F32)
        } else {
            self.tensor.clone()
        }
    }

    pub(super) fn columns(&self, from: usize, to: usize) -> Tensor<2> {
        let [rows, _] = self.tensor.dims();
        let part = self.tensor.clone().slice([0..rows, from..to]);
        if self.half {
            let _span = probe::span(Cat::Widen);
            probe::widened(rows * (to - from));
            part.cast(DType::F32)
        } else {
            part
        }
    }

    pub(super) fn width(&self) -> usize {
        self.tensor.dims()[1]
    }

    pub(super) fn bytes(&self) -> usize {
        self.tensor.shape().num_elements() * if self.half { 2 } else { 4 }
    }
}

pub(super) struct Embedding {
    pub rows: Vec<half::bf16>,
    pub hidden: usize,
}

impl Embedding {
    pub(super) fn row(&self, id: i64) -> Option<impl Iterator<Item = f32> + '_> {
        let id = usize::try_from(id).ok()?;
        let row = self.rows.get(id * self.hidden..(id + 1) * self.hidden)?;
        Some(row.iter().map(|value| value.to_f32()))
    }
}

#![allow(dead_code)]

use anyhow::{Context, Result, ensure};
use burn::prelude::*;
use burn::tensor::DType;
use safetensors::SafeTensors;

pub fn values(dump: &SafeTensors, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let view = dump.tensor(name).with_context(|| name.to_string())?;
    ensure!(
        view.dtype() == safetensors::Dtype::F32,
        "{name} is {:?}, not F32",
        view.dtype()
    );
    let values = view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok((values, view.shape().to_vec()))
}

pub fn floats<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .cast(DType::F32)
        .into_data()
        .try_to_vec()
        .expect("cast to f32")
}

pub fn rms(values: &[f32]) -> f64 {
    let energy: f64 = values.iter().map(|v| (*v as f64).powi(2)).sum();
    (energy / values.len() as f64).sqrt()
}

pub fn error(got: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(got.len(), reference.len(), "lengths differ");
    let energy: f64 = reference.iter().map(|v| (*v as f64).powi(2)).sum();
    let error: f64 = got
        .iter()
        .zip(reference)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    (error / energy).sqrt()
}

pub fn error_against(got: &[f32], reference: &[f32], scale: f64) -> f64 {
    assert_eq!(got.len(), reference.len(), "lengths differ");
    let error: f64 = got
        .iter()
        .zip(reference)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    (error / got.len() as f64).sqrt() / scale
}

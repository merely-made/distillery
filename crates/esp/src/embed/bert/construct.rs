use burn::module::Param;
use burn::nn::{Embedding, LayerNorm, LayerNormConfig, Linear};
use burn::tensor::{Device, Tensor};

pub fn linear_from_loaded(weight: Tensor<2>, bias: Tensor<1>, _device: &Device) -> Linear {
    Linear {
        weight: Param::from_tensor(weight),
        bias: Some(Param::from_tensor(bias)),
    }
}

pub fn embedding_from_loaded(weight: Tensor<2>, _device: &Device) -> Embedding {
    Embedding {
        weight: Param::from_tensor(weight),
    }
}

pub fn layer_norm_from_loaded(
    gamma: Tensor<1>,
    beta: Tensor<1>,
    epsilon: f64,
    device: &Device,
) -> LayerNorm {
    let [size] = gamma.dims();
    let mut ln = LayerNormConfig::new(size)
        .with_epsilon(epsilon)
        .init(device);
    ln.gamma = Param::from_tensor(gamma);
    ln.beta = Some(Param::from_tensor(beta));
    ln
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_from_loaded_round_trips_a_known_weight() {
        let device = Device::flex();
        let w = Tensor::<2>::from_data([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &device);
        let b = Tensor::<1>::from_data([0.5, 0.5, 0.5], &device);
        let linear = linear_from_loaded(w, b, &device);
        let x = Tensor::<2>::from_data([[1.0, 2.0]], &device);
        let y = linear.forward(x);
        let v = y.into_data().try_to_vec::<f32>().unwrap();
        let approx = |a: f32, b: f32| (a - b).abs() < 1.0e-5;
        assert!(approx(v[0], 1.5), "v[0] = {}", v[0]);
        assert!(approx(v[1], 2.5), "v[1] = {}", v[1]);
        assert!(approx(v[2], 0.5), "v[2] = {}", v[2]);
    }

    #[test]
    fn embedding_from_loaded_round_trips_lookups() {
        let device = Device::flex();
        let w = Tensor::<2>::from_data(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 0.0],
                [0.0, -1.0],
            ],
            &device,
        );
        let emb = embedding_from_loaded(w, &device);
        let ids = Tensor::<2, burn::tensor::Int>::from_data([[0, 2]], &device);
        let out = emb.forward(ids);
        let v = out.into_data().try_to_vec::<f32>().unwrap();
        let approx = |a: f32, b: f32| (a - b).abs() < 1.0e-5;
        assert!(approx(v[0], 1.0));
        assert!(approx(v[1], 0.0));
        assert!(approx(v[2], -1.0));
        assert!(approx(v[3], 0.0));
    }

    #[test]
    fn layer_norm_from_loaded_applies_gamma_and_beta() {
        let device = Device::flex();
        let gamma = Tensor::<1>::from_data([1.0, 1.0, 1.0, 1.0], &device);
        let beta = Tensor::<1>::from_data([0.0, 0.0, 0.0, 0.0], &device);
        let ln = layer_norm_from_loaded(gamma, beta, 1.0e-5, &device);
        let x = Tensor::<2>::from_data([[1.0, 2.0, 3.0, 4.0]], &device);
        let y = ln.forward(x);
        let v = y.into_data().try_to_vec::<f32>().unwrap();
        let mean: f32 = v.iter().sum::<f32>() / v.len() as f32;
        assert!(mean.abs() < 1.0e-4, "mean = {}", mean);
    }

    #[test]
    fn layer_norm_from_loaded_with_nontrivial_gamma_scales_output() {
        let device = Device::flex();
        let gamma = Tensor::<1>::from_data([2.0, 2.0, 2.0, 2.0], &device);
        let beta = Tensor::<1>::from_data([0.0, 0.0, 0.0, 0.0], &device);
        let ln = layer_norm_from_loaded(gamma, beta, 1.0e-5, &device);
        let x = Tensor::<2>::from_data([[1.0, 2.0, 3.0, 4.0]], &device);
        let y = ln.forward(x);
        let v = y.into_data().try_to_vec::<f32>().unwrap();
        assert!(v.iter().any(|x| x.abs() > 1.5));
    }

    #[test]
    fn linear_from_loaded_no_nans() {
        let device = Device::flex();
        let w = Tensor::<2>::random(
            [16, 32],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let b = Tensor::<1>::random([32], burn::tensor::Distribution::Normal(0.0, 1.0), &device);
        let linear = linear_from_loaded(w, b, &device);
        let x = Tensor::<2>::random(
            [4, 16],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let y = linear.forward(x);
        let v = y.into_data().try_to_vec::<f32>().unwrap();
        assert!(v.iter().all(|x| !x.is_nan() && !x.is_infinite()));
    }
}

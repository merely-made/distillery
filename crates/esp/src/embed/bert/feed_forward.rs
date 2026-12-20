use burn::module::Module;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::gelu;
use burn::tensor::{Device, Tensor};

use super::config::BertConfig;

#[derive(Module, Debug)]
pub struct BertIntermediate {
    dense: Linear,
}

impl BertIntermediate {
    pub fn new(config: &BertConfig, device: &Device) -> Self {
        Self {
            dense: LinearConfig::new(config.hidden_size, config.intermediate_size).init(device),
        }
    }

    pub fn from_loaded(loaded: &super::loaded::LoadedBertLayer, device: &Device) -> Self {
        Self {
            dense: super::construct::linear_from_loaded(
                loaded.inter_w.clone(),
                loaded.inter_b.clone(),
                device,
            ),
        }
    }

    pub fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        gelu(self.dense.forward(hidden))
    }
}

#[derive(Module, Debug)]
pub struct BertOutput {
    dense: Linear,
    layer_norm: LayerNorm,
}

impl BertOutput {
    pub fn new(config: &BertConfig, device: &Device) -> Self {
        Self {
            dense: LinearConfig::new(config.intermediate_size, config.hidden_size).init(device),
            layer_norm: LayerNormConfig::new(config.hidden_size)
                .with_epsilon(config.layer_norm_eps)
                .init(device),
        }
    }

    pub fn from_loaded(
        config: &BertConfig,
        loaded: &super::loaded::LoadedBertLayer,
        device: &Device,
    ) -> Self {
        Self {
            dense: super::construct::linear_from_loaded(
                loaded.out_w.clone(),
                loaded.out_b.clone(),
                device,
            ),
            layer_norm: super::construct::layer_norm_from_loaded(
                loaded.out_ln_gamma.clone(),
                loaded.out_ln_beta.clone(),
                config.layer_norm_eps,
                device,
            ),
        }
    }

    pub fn forward(&self, intermediate: Tensor<3>, residual: Tensor<3>) -> Tensor<3> {
        let projected = self.dense.forward(intermediate);
        self.layer_norm.forward(projected + residual)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::bert::config::MINILM_L6_V2;

    fn config() -> BertConfig {
        let mut c = MINILM_L6_V2.clone();
        c.hidden_act = "gelu".to_string();
        c
    }

    fn rand(shape: [usize; 3]) -> Tensor<3> {
        let device = Device::flex();
        Tensor::random(shape, burn::tensor::Distribution::Normal(0.0, 1.0), &device)
    }

    #[test]
    fn intermediate_expands_to_intermediate_size() {
        let device = Device::flex();
        let cfg = config();
        let layer: BertIntermediate = BertIntermediate::new(&cfg, &device);
        let input = rand([2, 8, cfg.hidden_size]);
        let out = layer.forward(input);
        assert_eq!(out.dims(), [2, 8, cfg.intermediate_size]);
    }

    #[test]
    fn output_contracts_to_hidden_size() {
        let device = Device::flex();
        let cfg = config();
        let layer: BertOutput = BertOutput::new(&cfg, &device);
        let intermediate = rand([2, 8, cfg.intermediate_size]);
        let residual = rand([2, 8, cfg.hidden_size]);
        let out = layer.forward(intermediate, residual);
        assert_eq!(out.dims(), [2, 8, cfg.hidden_size]);
    }

    #[test]
    fn intermediate_no_nans() {
        let device = Device::flex();
        let layer: BertIntermediate = BertIntermediate::new(&config(), &device);
        let input = rand([1, 4, 384]);
        let out = layer.forward(input);
        let v = out.into_data().try_to_vec::<f32>().unwrap();
        assert!(v.iter().all(|x| !x.is_nan() && !x.is_infinite()));
    }
}

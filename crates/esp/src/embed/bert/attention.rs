use burn::module::Module;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::softmax;
use burn::tensor::{Device, Tensor};

use super::config::BertConfig;

#[derive(Module, Debug)]
pub struct BertSelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    #[module(skip)]
    num_heads: usize,
    #[module(skip)]
    head_dim: usize,
}

impl BertSelfAttention {
    pub fn new(config: &BertConfig, device: &Device) -> Self {
        let head_dim = config.head_dim();
        Self {
            query: LinearConfig::new(config.hidden_size, config.hidden_size).init(device),
            key: LinearConfig::new(config.hidden_size, config.hidden_size).init(device),
            value: LinearConfig::new(config.hidden_size, config.hidden_size).init(device),
            num_heads: config.num_attention_heads,
            head_dim,
        }
    }

    pub fn from_loaded(
        config: &BertConfig,
        loaded: &super::loaded::LoadedBertLayer,
        device: &Device,
    ) -> Self {
        Self {
            query: super::construct::linear_from_loaded(
                loaded.q_w.clone(),
                loaded.q_b.clone(),
                device,
            ),
            key: super::construct::linear_from_loaded(
                loaded.k_w.clone(),
                loaded.k_b.clone(),
                device,
            ),
            value: super::construct::linear_from_loaded(
                loaded.v_w.clone(),
                loaded.v_b.clone(),
                device,
            ),
            num_heads: config.num_attention_heads,
            head_dim: config.head_dim(),
        }
    }

    pub fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        let [batch, seq_len, hidden_size] = hidden.dims();
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;

        let q = self.query.forward(hidden.clone());
        let k = self.key.forward(hidden.clone());
        let v = self.value.forward(hidden);

        let q = q
            .reshape([batch, seq_len, num_heads, head_dim])
            .swap_dims(1, 2);
        let k = k
            .reshape([batch, seq_len, num_heads, head_dim])
            .swap_dims(1, 2);
        let v = v
            .reshape([batch, seq_len, num_heads, head_dim])
            .swap_dims(1, 2);

        let scale = (head_dim as f32).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)).div_scalar(scale);
        let attn = softmax(scores, 3);

        let context = attn.matmul(v);

        context
            .swap_dims(1, 2)
            .reshape([batch, seq_len, hidden_size])
    }
}

#[derive(Module, Debug)]
pub struct BertSelfOutput {
    dense: Linear,
    layer_norm: LayerNorm,
}

impl BertSelfOutput {
    pub fn new(config: &BertConfig, device: &Device) -> Self {
        Self {
            dense: LinearConfig::new(config.hidden_size, config.hidden_size).init(device),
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
                loaded.attn_out_w.clone(),
                loaded.attn_out_b.clone(),
                device,
            ),
            layer_norm: super::construct::layer_norm_from_loaded(
                loaded.attn_ln_gamma.clone(),
                loaded.attn_ln_beta.clone(),
                config.layer_norm_eps,
                device,
            ),
        }
    }

    pub fn forward(&self, attn: Tensor<3>, residual: Tensor<3>) -> Tensor<3> {
        let projected = self.dense.forward(attn);
        self.layer_norm.forward(projected + residual)
    }
}

#[derive(Module, Debug)]
pub struct BertAttention {
    self_attention: BertSelfAttention,
    output: BertSelfOutput,
}

impl BertAttention {
    pub fn new(config: &BertConfig, device: &Device) -> Self {
        Self {
            self_attention: BertSelfAttention::new(config, device),
            output: BertSelfOutput::new(config, device),
        }
    }

    pub fn from_loaded(
        config: &BertConfig,
        loaded: &super::loaded::LoadedBertLayer,
        device: &Device,
    ) -> Self {
        Self {
            self_attention: BertSelfAttention::from_loaded(config, loaded, device),
            output: BertSelfOutput::from_loaded(config, loaded, device),
        }
    }

    pub fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        let attn = self.self_attention.forward(hidden.clone());
        self.output.forward(attn, hidden)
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

    fn rand_input(batch: usize, seq: usize, hidden: usize) -> Tensor<3> {
        let device = Device::flex();
        Tensor::random(
            [batch, seq, hidden],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        )
    }

    #[test]
    fn self_attention_returns_input_shape() {
        let device = Device::flex();
        let attn: BertSelfAttention = BertSelfAttention::new(&config(), &device);
        let input = rand_input(2, 8, 384);
        let out = attn.forward(input);
        assert_eq!(out.dims(), [2, 8, 384]);
    }

    #[test]
    fn self_output_returns_input_shape() {
        let device = Device::flex();
        let so: BertSelfOutput = BertSelfOutput::new(&config(), &device);
        let attn = rand_input(2, 8, 384);
        let residual = rand_input(2, 8, 384);
        let out = so.forward(attn, residual);
        assert_eq!(out.dims(), [2, 8, 384]);
    }

    #[test]
    fn full_attention_block_returns_input_shape() {
        let device = Device::flex();
        let block: BertAttention = BertAttention::new(&config(), &device);
        let input = rand_input(2, 8, 384);
        let out = block.forward(input);
        assert_eq!(out.dims(), [2, 8, 384]);
    }

    #[test]
    fn attention_handles_single_token_sequence() {
        let device = Device::flex();
        let block: BertAttention = BertAttention::new(&config(), &device);
        let input = rand_input(1, 1, 384);
        let out = block.forward(input);
        assert_eq!(out.dims(), [1, 1, 384]);
    }

    #[test]
    fn attention_no_nans_on_random_input() {
        let device = Device::flex();
        let block: BertAttention = BertAttention::new(&config(), &device);
        let input = rand_input(2, 16, 384);
        let out = block.forward(input);
        let data = out.into_data();
        let values = data.try_to_vec::<f32>().unwrap();
        assert!(values.iter().all(|x| !x.is_nan()), "produced NaN values");
        assert!(
            values.iter().all(|x| !x.is_infinite()),
            "produced Inf values"
        );
    }
}

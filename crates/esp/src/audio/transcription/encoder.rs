use burn::prelude::*;
use burn::tensor::activation::{glu, relu, silu, softmax};
use burn::tensor::{DType, TensorData};

use super::config::Config;
use super::layers::{BatchNorm, Conv1d, Conv2d, LayerNorm, Linear, Result, exact};
use crate::audio::weights::Source;

struct Subsampling {
    stem: Conv2d,
    stages: Vec<(Conv2d, Conv2d)>,
    linear: Linear,
}

impl Subsampling {
    fn load(source: &Source, name: &str, config: &Config) -> Result<Self> {
        let channels = config.subsampling_channels;
        let layer = |index: usize| format!("{name}.layers.{index}");
        Ok(Self {
            stem: Conv2d::load(source, &layer(0), [1, channels], 3, 2, 1)?,
            stages: (0..config.subsampling_stages - 1)
                .map(|stage| {
                    let first = 2 + 3 * stage;
                    Ok((
                        Conv2d::load(source, &layer(first), [channels; 2], 3, 2, channels)?,
                        Conv2d::load(source, &layer(first + 1), [channels; 2], 1, 1, 1)?,
                    ))
                })
                .collect::<Result<_>>()?,
            linear: Linear::load(
                source,
                &format!("{name}.linear"),
                channels * config.subsampled_mels(),
                config.hidden,
            )?,
        })
    }

    fn forward(&self, features: Tensor<3>) -> Tensor<3> {
        let mut x = relu(self.stem.forward(features.unsqueeze_dim::<4>(1)));
        for (depthwise, pointwise) in &self.stages {
            x = relu(pointwise.forward(depthwise.forward(x)));
        }
        let [batch, channels, frames, mels] = x.dims();
        self.linear
            .forward(x.swap_dims(1, 2).reshape([batch, frames, channels * mels]))
    }
}

struct FeedForward {
    norm: LayerNorm,
    expand: Linear,
    contract: Linear,
}

impl FeedForward {
    fn load(source: &Source, layer: &str, which: usize, config: &Config) -> Result<Self> {
        let name = format!("{layer}.feed_forward{which}");
        let (hidden, inner) = (config.hidden, config.intermediate);
        Ok(Self {
            norm: LayerNorm::load(source, &format!("{layer}.norm_feed_forward{which}"), hidden)?,
            expand: Linear::load(source, &format!("{name}.linear1"), hidden, inner)?,
            contract: Linear::load(source, &format!("{name}.linear2"), inner, hidden)?,
        })
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.contract
            .forward(silu(self.expand.forward(self.norm.forward(x))))
    }
}

struct Attention {
    norm: LayerNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    position: Linear,
    content_bias: Tensor<4>,
    position_bias: Tensor<4>,
}

impl Attention {
    fn load(source: &Source, layer: &str, config: &Config) -> Result<Self> {
        let (hidden, heads) = (config.hidden, config.heads);
        let linear =
            |part: &str| Linear::load(source, &format!("{layer}.self_attn.{part}"), hidden, hidden);
        let bias = |part: &str| {
            let size = hidden / heads;
            let bias: Tensor<2> =
                exact(source, &format!("{layer}.self_attn.{part}"), [heads, size])?;
            Result::Ok(bias.reshape([1, heads, 1, size]))
        };
        Ok(Self {
            norm: LayerNorm::load(source, &format!("{layer}.norm_self_att"), hidden)?,
            query: linear("q_proj")?,
            key: linear("k_proj")?,
            value: linear("v_proj")?,
            output: linear("o_proj")?,
            position: linear("relative_k_proj")?,
            content_bias: bias("bias_u")?,
            position_bias: bias("bias_v")?,
        })
    }

    fn forward(&self, x: Tensor<3>, positions: Tensor<3>) -> Tensor<3> {
        let [batch, frames, hidden] = x.dims();
        let [_, heads, _, size] = self.content_bias.dims();
        let split = |t: Tensor<3>| {
            let [batch, rows, _] = t.dims();
            t.reshape([batch, rows, heads, size]).swap_dims(1, 2)
        };
        let x = self.norm.forward(x);
        let query = split(self.query.forward(x.clone()));
        let key = split(self.key.forward(x.clone()));
        let value = split(self.value.forward(x));
        let position = split(self.position.forward(positions));

        let content = (query.clone() + self.content_bias.clone()).matmul(key.swap_dims(2, 3));
        let relative = (query + self.position_bias.clone()).matmul(position.swap_dims(2, 3));
        let scores = (content + shift(relative)) * (size as f32).sqrt().recip();
        let mixed = softmax(scores, 3)
            .matmul(value)
            .swap_dims(1, 2)
            .reshape([batch, frames, hidden]);
        self.output.forward(mixed)
    }
}

fn shift(scores: Tensor<4>) -> Tensor<4> {
    let [batch, heads, frames, positions] = scores.dims();
    let column = Tensor::zeros(
        [batch, heads, frames, 1],
        (&scores.device(), scores.dtype()),
    );
    Tensor::cat(vec![column, scores], 3)
        .reshape([batch, heads, positions + 1, frames])
        .narrow(2, 1, positions)
        .reshape([batch, heads, frames, positions])
        .narrow(3, 0, frames)
}

struct Convolution {
    norm: LayerNorm,
    expand: Conv1d,
    depthwise: Conv1d,
    batch_norm: BatchNorm,
    contract: Conv1d,
}

impl Convolution {
    fn load(source: &Source, layer: &str, config: &Config) -> Result<Self> {
        let hidden = config.hidden;
        let name = |part: &str| format!("{layer}.conv.{part}");
        Ok(Self {
            norm: LayerNorm::load(source, &format!("{layer}.norm_conv"), hidden)?,
            expand: Conv1d::load(source, &name("pointwise_conv1"), [hidden, 2 * hidden], 1, 1)?,
            depthwise: Conv1d::load(
                source,
                &name("depthwise_conv"),
                [hidden; 2],
                config.conv_kernel,
                hidden,
            )?,
            batch_norm: BatchNorm::load(source, &name("norm"), hidden)?,
            contract: Conv1d::load(source, &name("pointwise_conv2"), [hidden; 2], 1, 1)?,
        })
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let x = self.norm.forward(x).swap_dims(1, 2);
        let x = self.depthwise.forward(glu(self.expand.forward(x), 1));
        self.contract
            .forward(silu(self.batch_norm.forward(x)))
            .swap_dims(1, 2)
    }
}

struct Block {
    first: FeedForward,
    attention: Attention,
    convolution: Convolution,
    second: FeedForward,
    norm: LayerNorm,
}

impl Block {
    fn load(source: &Source, name: &str, config: &Config) -> Result<Self> {
        Ok(Self {
            first: FeedForward::load(source, name, 1, config)?,
            attention: Attention::load(source, name, config)?,
            convolution: Convolution::load(source, name, config)?,
            second: FeedForward::load(source, name, 2, config)?,
            norm: LayerNorm::load(source, &format!("{name}.norm_out"), config.hidden)?,
        })
    }

    fn forward(&self, x: Tensor<3>, positions: Tensor<3>) -> Tensor<3> {
        let x = x.clone() + self.first.forward(x) * 0.5;
        let x = x.clone() + self.attention.forward(x, positions);
        let x = x.clone() + self.convolution.forward(x);
        let x = x.clone() + self.second.forward(x) * 0.5;
        self.norm.forward(x)
    }
}

pub struct Encoder {
    subsampling: Subsampling,
    blocks: Vec<Block>,
    projector: Linear,
    scale: Option<f32>,
}

impl Encoder {
    pub fn load(source: &Source, config: &Config) -> Result<Self> {
        Ok(Self {
            subsampling: Subsampling::load(source, "encoder.subsampling", config)?,
            blocks: (0..config.layers)
                .map(|layer| Block::load(source, &format!("encoder.layers.{layer}"), config))
                .collect::<Result<_>>()?,
            projector: Linear::load(
                source,
                "encoder_projector",
                config.hidden,
                config.decoder_hidden,
            )?,
            scale: config.scale_input.then(|| (config.hidden as f32).sqrt()),
        })
    }

    #[must_use]
    pub fn forward(&self, features: Tensor<3>) -> Tensor<3> {
        self.forward_traced(features, &mut |_, _| {})
    }

    pub fn forward_traced(
        &self,
        features: Tensor<3>,
        trace: &mut dyn FnMut(&str, &Tensor<3>),
    ) -> Tensor<3> {
        let mut x = self.subsampling.forward(features);
        trace("subsampling", &x);
        if let Some(scale) = self.scale {
            x = x * scale;
        }
        let [_, frames, hidden] = x.dims();
        let positions = position_table(frames, hidden, &x.device(), x.dtype());
        for (index, block) in self.blocks.iter().enumerate() {
            x = block.forward(x, positions.clone());
            trace(&format!("layer{index}"), &x);
        }
        let x = self.projector.forward(x);
        trace("projected", &x);
        x
    }
}

fn position_table(frames: usize, hidden: usize, device: &Device, dtype: DType) -> Tensor<3> {
    let rows = 2 * frames - 1;
    let rates: Vec<f32> = (0..hidden / 2)
        .map(|i| 1.0 / 10_000f32.powf((2 * i) as f32 / hidden as f32))
        .collect();
    let mut values = Vec::with_capacity(rows * hidden);
    for row in 0..rows {
        let position = (frames - 1) as f32 - row as f32;
        for rate in &rates {
            let (sin, cos) = (position * rate).sin_cos();
            values.extend([sin, cos]);
        }
    }
    Tensor::<3>::from_data(TensorData::new(values, [1, rows, hidden]), device).cast(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_lines_each_query_up_with_its_relative_positions() {
        let device = Device::flex();
        let frames = 4;
        let row: Vec<f32> = (0..2 * frames - 1)
            .map(|i| (frames as f32 - 1.0) - i as f32)
            .collect();
        let scores = Tensor::<4>::from_data(
            TensorData::new(row.repeat(frames), [1, 1, frames, 2 * frames - 1]),
            &device,
        );
        let shifted: Vec<f32> = shift(scores).into_data().try_to_vec().expect("f32");
        for query in 0..frames {
            for key in 0..frames {
                assert_eq!(shifted[query * frames + key], query as f32 - key as f32);
            }
        }
    }
}

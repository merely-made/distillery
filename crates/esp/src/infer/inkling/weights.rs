use burn::tensor::{Device, Tensor, TensorData};

use super::held::{Embedding, OrdinaryHold, Weight, f16_bytes};
use super::names::TEXT;
use super::config::TextConfig;
use super::{Checkpoint, bad_weights};
use crate::infer::InferError;

const TENSOR_LIMIT: usize = 2 << 30;

pub(super) enum KeyValueConv {
    Fixed(Tensor<2>),
    Varying { fixed: Tensor<2>, project: Weight },
}

pub(super) struct Attention {
    pub sliding: bool,
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub extent: usize,
    pub query: Weight,
    pub key: Weight,
    pub value: Weight,
    pub output: Weight,
    pub gate: Weight,
    pub sink: Weight,
    pub relative: Weight,
    pub query_scale: Tensor<3>,
    pub relative_scale: Tensor<3>,
    pub relative_profiles: Tensor<2>,
    pub key_conv: KeyValueConv,
    pub value_conv: KeyValueConv,
}

pub(super) enum InputNorms {
    Shared(Tensor<1>),
    Each { query: Tensor<1>, key: Tensor<1>, value: Tensor<1> },
}

pub(super) struct MessageGate {
    pub down: Weight,
    pub forget: Weight,
    pub gain: Weight,
}

pub(super) struct Layer {
    pub boundary: bool,
    pub attention_queries: Option<Tensor<2>>,
    pub mlp_query: Tensor<2>,
    pub input_norms: InputNorms,
    pub mlp_norm: Tensor<1>,
    pub attention: Attention,
    pub attention_conv: Tensor<2>,
    pub mlp_conv: Tensor<2>,
    pub router: Weight,
    pub router_bias: Vec<f32>,
    pub gates: Option<[MessageGate; 4]>,
}

pub(super) struct Weights {
    pub embed: Embedding,
    pub embed_norm: Tensor<1>,
    pub unembed: Weight,
}

pub(super) struct Span {
    pub range: std::ops::Range<usize>,
    pub layers: Vec<Layer>,
    pub message_queries: Vec<Tensor<2>>,
    pub output: Option<(Tensor<2>, Tensor<1>)>,
}

struct Reader<'a> {
    checkpoint: &'a mut Checkpoint,
    device: &'a Device,
    hold: OrdinaryHold,
}

impl Reader<'_> {
    fn values(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), InferError> {
        let name = format!("{TEXT}{name}");
        let shape = self.checkpoint.shape(&name)?;
        Ok((shape, self.checkpoint.read_f32(&name, TENSOR_LIMIT)?))
    }

    fn vector(&mut self, name: &str) -> Result<Tensor<1>, InferError> {
        let (_, values) = self.values(name)?;
        let length = values.len();
        Ok(Tensor::from_data(TensorData::new(values, [length]), self.device))
    }

    fn matrix(&mut self, name: &str) -> Result<Tensor<2>, InferError> {
        let (shape, values) = self.values(name)?;
        let rows = if shape.len() == 1 { 1 } else { shape[0] };
        let columns = values.len() / rows.max(1);
        Ok(Tensor::from_data(TensorData::new(values, [rows, columns]), self.device))
    }

    fn weight(&mut self, name: &str) -> Result<Weight, InferError> {
        let (shape, values) = self.values(name)?;
        let rows = if shape.len() == 1 { 1 } else { shape[0] };
        let columns = values.len() / rows.max(1);
        Weight::new(values, rows, columns, self.hold, self.device)
    }

    fn transposed(&mut self, name: &str) -> Result<Tensor<2>, InferError> {
        Ok(self.matrix(name)?.swap_dims(0, 1))
    }
}

const ROW_CHUNK: usize = 16_384;

impl Reader<'_> {
    fn unembed(&mut self, rows: usize, hidden: usize) -> Result<Weight, InferError> {
        let name = format!("{TEXT}unembed.weight");
        if self.hold == OrdinaryHold::F32 {
            let values = self.checkpoint.read_rows_f32(&name, 0, rows)?;
            return Weight::new(values, rows, hidden, self.hold, self.device);
        }
        let mut bytes = Vec::with_capacity(rows * hidden * 2);
        for first in (0..rows).step_by(ROW_CHUNK) {
            let part = self.checkpoint.read_rows_f32(&name, first, ROW_CHUNK.min(rows - first))?;
            f16_bytes(&part, &mut bytes)?;
        }
        Weight::from_f16_bytes(bytes, rows, hidden, self.device)
    }

    fn embedding(&mut self, rows: usize, hidden: usize) -> Result<Embedding, InferError> {
        let name = format!("{TEXT}embed.weight");
        let mut values = Vec::with_capacity(rows * hidden);
        for first in (0..rows).step_by(ROW_CHUNK) {
            values.extend(self.checkpoint.read_bf16_rows(&name, first, ROW_CHUNK.min(rows - first))?);
        }
        Ok(Embedding { rows: values, hidden })
    }
}

impl Reader<'_> {
    fn layer(&mut self, config: &TextConfig, layer: usize) -> Result<Layer, InferError> {
        let r = self;
        let p = format!("layers.{layer}.");
        let sliding = config.is_sliding(layer);
        let (heads, kv_heads, width, extent) = config.attention_shape(layer);
        let key_value_conv = |r: &mut Reader, side: &str| -> Result<KeyValueConv, InferError> {
            if sliding {
                return Ok(KeyValueConv::Fixed(r.transposed(&format!("{p}attn.{side}_sconv.weight"))?));
            }
            Ok(KeyValueConv::Varying {
                fixed: r.matrix(&format!("{p}attn.{side}_sconv.static_w"))?,
                project: r.weight(&format!("{p}attn.{side}_sconv.weight_proj"))?,
            })
        };
        let attention = Attention {
            sliding,
            heads,
            kv_heads,
            width,
            extent,
            key_conv: key_value_conv(r, "k")?,
            value_conv: key_value_conv(r, "v")?,
            query: r.weight(&format!("{p}attn.wq_du.weight"))?,
            key: r.weight(&format!("{p}attn.wk_dv.weight"))?,
            value: r.weight(&format!("{p}attn.wv_dv.weight"))?,
            output: r.weight(&format!("{p}attn.wo_ud.weight"))?,
            gate: r.weight(&format!("{p}attn.gate_attn.weight"))?,
            sink: r.weight(&format!("{p}attn.attn_sink_proj.weight"))?,
            relative: r.weight(&format!("{p}attn.wr_du.weight"))?,
            query_scale: r.matrix(&format!("{p}attn.q_l2_clip.scale"))?.unsqueeze::<3>(),
            relative_scale: r.matrix(&format!("{p}attn.rel_l2_clip.scale"))?.unsqueeze::<3>(),
            relative_profiles: r.matrix(&format!("{p}attn.rel_logits_proj.proj"))?,
        };
        let input_norms = if sliding {
            InputNorms::Shared(r.vector(&format!("{p}attn_norm.weight"))?)
        } else {
            InputNorms::Each {
                query: r.vector(&format!("{p}q_input_norm.weight"))?,
                key: r.vector(&format!("{p}k_input_norm.weight"))?,
                value: r.vector(&format!("{p}v_input_norm.weight"))?,
            }
        };
        let gates = if config.is_loop(layer) {
            let mut gate = |name: &str| -> Result<MessageGate, InferError> {
                Ok(MessageGate {
                    down: r.weight(&format!("{p}controllers.{name}.down_weight"))?,
                    forget: r.weight(&format!("{p}controllers.{name}.forget_weight"))?,
                    gain: r.weight(&format!("{p}controllers.{name}.gain_weight"))?,
                })
            };
            Some([gate("attn")?, gate("k")?, gate("v")?, gate("mlp")?])
        } else {
            None
        };
        let (_, router_bias) = r.values(&format!("{p}mlp.gate.bias"))?;
        Ok(Layer {
            boundary: config.is_block_boundary(layer),
            attention_queries: match layer {
                0 => None,
                _ => Some(r.matrix(&format!("attn_res.attn_queries.{}", layer - 1))?),
            },
            mlp_query: r.matrix(&format!("attn_res.mlp_queries.{layer}"))?,
            input_norms,
            mlp_norm: r.vector(&format!("{p}mlp_norm.weight"))?,
            attention,
            attention_conv: r.transposed(&format!("{p}attn_sconv.weight"))?,
            mlp_conv: r.transposed(&format!("{p}mlp_sconv.weight"))?,
            router: r.weight(&format!("{p}mlp.gate.weight"))?,
            router_bias,
            gates,
        })
    }

    fn message_queries(&mut self, config: &TextConfig) -> Result<Vec<Tensor<2>>, InferError> {
        let hidden = config.hidden_size;
        let (_, outer) = self.values("middle_cycle_cross_pass_queries")?;
        let (_, inner) = self.values("middle_cycle_cross_pass_kv_queries")?;
        Ok((0..config.loop_layers())
            .map(|layer| {
                let pair = |values: &[f32], index: usize| {
                    values[(2 * layer + index) * hidden..(2 * layer + index + 1) * hidden].to_vec()
                };
                let rows = [pair(&outer, 0), pair(&inner, 0), pair(&inner, 1), pair(&outer, 1)].concat();
                Tensor::from_data(TensorData::new(rows, [4, hidden]), self.device)
            })
            .collect())
    }
}

fn check_taps(config: &TextConfig) -> Result<(), InferError> {
    if config.sconv_kernel_size < 2 {
        return Err(bad_weights("sconv_kernel_size below 2"));
    }
    Ok(())
}

impl Weights {
    pub(super) fn read(checkpoint: &mut Checkpoint, device: &Device, hold: OrdinaryHold) -> Result<Self, InferError> {
        let config = checkpoint.config().text_config.clone();
        check_taps(&config)?;
        let mut r = Reader { checkpoint, device, hold };
        let unembed = r.unembed(config.unpadded_vocab_size, config.hidden_size)?;
        let embed = r.embedding(config.vocab_size, config.hidden_size)?;
        Ok(Self { embed, embed_norm: r.vector("embed_norm.weight")?, unembed })
    }
}

impl Span {
    pub(super) fn read(
        checkpoint: &mut Checkpoint,
        device: &Device,
        hold: OrdinaryHold,
        range: std::ops::Range<usize>,
    ) -> Result<Self, InferError> {
        let config = checkpoint.config().text_config.clone();
        check_taps(&config)?;
        let mut r = Reader { checkpoint, device, hold };
        let layers = range.clone().map(|layer| r.layer(&config, layer)).collect::<Result<_, _>>()?;
        let looped = range.contains(&config.loop_config.core_start);
        let message_queries = if looped { r.message_queries(&config)? } else { Vec::new() };
        let output = match range.end == config.num_hidden_layers {
            true => Some((r.matrix("attn_res.output_query")?, r.vector("norm.weight")?)),
            false => None,
        };
        Ok(Self { range, layers, message_queries, output })
    }

    pub(super) fn layer(&self, index: usize) -> &Layer {
        &self.layers[index - self.range.start]
    }
}

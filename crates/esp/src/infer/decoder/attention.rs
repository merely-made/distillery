use burn::nn::{Linear, RmsNorm};
use burn::tensor::activation::softmax;
use burn::tensor::{Bool, Device, Tensor, TensorData};

use super::config::DecoderConfig;

#[derive(Debug)]
pub struct LlamaRotaryEncoding {
    cos: Tensor<2>,
    sin: Tensor<2>,
}

impl LlamaRotaryEncoding {
    pub fn new(max_sequence_length: usize, head_dim: usize, theta: f32, device: &Device) -> Self {
        Self::with_scaling(max_sequence_length, head_dim, theta, None, device)
    }

    pub fn for_config(config: &DecoderConfig, device: &Device) -> Self {
        Self::with_scaling(
            config.max_position_embeddings,
            config.head_dim(),
            config.rope_theta,
            config.rope_scaling.as_ref(),
            device,
        )
    }

    fn with_scaling(
        max_sequence_length: usize,
        head_dim: usize,
        theta: f32,
        scaling: Option<&super::config::RopeScaling>,
        device: &Device,
    ) -> Self {
        assert!(head_dim.is_multiple_of(2), "rotary head_dim must be even");
        let half = head_dim / 2;
        let mut cos = Vec::with_capacity(max_sequence_length * head_dim);
        let mut sin = Vec::with_capacity(max_sequence_length * head_dim);
        for position in 0..max_sequence_length {
            let mut row_cos = Vec::with_capacity(half);
            let mut row_sin = Vec::with_capacity(half);
            for index in 0..half {
                let inverse_frequency = 1.0 / theta.powf((2 * index) as f32 / head_dim as f32);
                let inverse_frequency =
                    scaling.map_or(inverse_frequency, |s| s.apply(inverse_frequency));
                let angle = position as f32 * inverse_frequency;
                row_cos.push(angle.cos());
                row_sin.push(angle.sin());
            }
            cos.extend_from_slice(&row_cos);
            cos.extend_from_slice(&row_cos);
            sin.extend_from_slice(&row_sin);
            sin.extend_from_slice(&row_sin);
        }
        Self {
            cos: Tensor::from_data(
                TensorData::new(cos, [max_sequence_length, head_dim]),
                device,
            ),
            sin: Tensor::from_data(
                TensorData::new(sin, [max_sequence_length, head_dim]),
                device,
            ),
        }
    }

    pub fn apply(&self, input: Tensor<4>, start: usize) -> Tensor<4> {
        let [batch, heads, sequence, head_dim] = input.dims();
        let dtype = input.dtype();
        let half = head_dim / 2;
        let cos = self
            .cos
            .clone()
            .slice([start..start + sequence, 0..head_dim])
            .reshape([1, 1, sequence, head_dim])
            .cast(dtype);
        let sin = self
            .sin
            .clone()
            .slice([start..start + sequence, 0..head_dim])
            .reshape([1, 1, sequence, head_dim])
            .cast(dtype);
        let first = input
            .clone()
            .slice([0..batch, 0..heads, 0..sequence, 0..half]);
        let second = input
            .clone()
            .slice([0..batch, 0..heads, 0..sequence, half..head_dim]);
        let rotated = Tensor::cat(vec![second.mul_scalar(-1.0), first], 3);
        input * cos + rotated * sin
    }
}

#[derive(Debug, Default)]
pub struct LayerKvCache {
    k: Option<Tensor<4>>,
    v: Option<Tensor<4>>,
}

impl LayerKvCache {
    fn append(&mut self, k_new: Tensor<4>, v_new: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        let k = match self.k.take() {
            Some(prev) => Tensor::cat(vec![prev, k_new], 2),
            None => k_new,
        };
        let v = match self.v.take() {
            Some(prev) => Tensor::cat(vec![prev, v_new], 2),
            None => v_new,
        };
        self.k = Some(k.clone());
        self.v = Some(v.clone());
        (k, v)
    }

    fn cached_len(&self) -> usize {
        self.k.as_ref().map(|k| k.dims()[2]).unwrap_or(0)
    }

    pub(super) fn truncate(&mut self, len: usize) {
        if len == 0 {
            (self.k, self.v) = (None, None);
        } else if len < self.cached_len() {
            let keep = |t: Tensor<4>| {
                let [b, h, _, d] = t.dims();
                t.slice([0..b, 0..h, 0..len, 0..d])
            };
            self.k = self.k.take().map(keep);
            self.v = self.v.take().map(keep);
        }
    }
}

pub(crate) fn linear_no_bias_from_loaded(weight: Tensor<2>, _device: &Device) -> Linear {
    Linear {
        weight: adopt_param(weight),
        bias: None,
    }
}

#[derive(Clone, Default)]
pub struct LoadedAttentionOptions {
    pub q_bias: Option<Tensor<1>>,
    pub k_bias: Option<Tensor<1>>,
    pub v_bias: Option<Tensor<1>>,
    pub o_bias: Option<Tensor<1>>,
    pub q_norm: Option<Tensor<1>>,
    pub k_norm: Option<Tensor<1>>,
    pub layer_index: usize,
}

pub(crate) fn adopt_param<const D: usize>(value: Tensor<D>) -> burn::module::Param<Tensor<D>> {
    burn::module::Param::initialized(burn::module::ParamId::new(), value)
}

#[derive(Debug)]
pub struct DecoderAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    window: Option<usize>,
}

impl DecoderAttention {
    pub fn from_loaded(
        config: &DecoderConfig,
        q_w: Tensor<2>,
        k_w: Tensor<2>,
        v_w: Tensor<2>,
        o_w: Tensor<2>,
        device: &Device,
    ) -> Self {
        Self::from_loaded_with_options(
            config,
            q_w,
            k_w,
            v_w,
            o_w,
            LoadedAttentionOptions::default(),
            device,
        )
    }

    pub fn from_loaded_with_options(
        config: &DecoderConfig,
        q_w: Tensor<2>,
        k_w: Tensor<2>,
        v_w: Tensor<2>,
        o_w: Tensor<2>,
        options: LoadedAttentionOptions,
        device: &Device,
    ) -> Self {
        let linear = |w, bias: Option<Tensor<1>>| Linear {
            weight: adopt_param(w),
            bias: bias.map(adopt_param),
        };
        let norm = |weight| super::layer::rms_norm_from_loaded(weight, config.rms_norm_eps, device);
        Self {
            q_proj: linear(q_w, options.q_bias),
            k_proj: linear(k_w, options.k_bias),
            v_proj: linear(v_w, options.v_bias),
            o_proj: linear(o_w, options.o_bias),
            n_heads: config.num_attention_heads,
            n_kv_heads: config.kv_heads(),
            head_dim: config.head_dim(),
            q_norm: options.q_norm.map(norm),
            k_norm: options.k_norm.map(norm),
            window: config.layer_window(options.layer_index),
        }
    }

    pub fn forward(&self, x: Tensor<3>, rope: &LlamaRotaryEncoding, start: usize) -> Tensor<3> {
        self.forward_cached(x, rope, &mut LayerKvCache::default(), start)
    }

    pub fn forward_cached(
        &self,
        x: Tensor<3>,
        rope: &LlamaRotaryEncoding,
        cache: &mut LayerKvCache,
        start: usize,
    ) -> Tensor<3> {
        let query_chunk = x.dims()[1];
        self.forward_cached_chunked(x, rope, cache, start, query_chunk)
            .expect("resident attention forward")
    }

    pub fn forward_cached_chunked(
        &self,
        x: Tensor<3>,
        rope: &LlamaRotaryEncoding,
        cache: &mut LayerKvCache,
        start: usize,
        query_chunk: usize,
    ) -> Result<Tensor<3>, crate::infer::InferError> {
        assert!(query_chunk > 0, "query chunk must be positive");
        let [batch, seq, _hidden] = x.dims();
        let past = cache.cached_len();
        let device = x.device();

        let split = |t: Tensor<3>, n: usize| -> Tensor<4> {
            t.reshape([batch, seq, n, self.head_dim]).swap_dims(1, 2)
        };
        let q = split(self.q_proj.forward(x.clone()), self.n_heads);
        let k = split(self.k_proj.forward(x.clone()), self.n_kv_heads);
        let v = split(self.v_proj.forward(x), self.n_kv_heads);
        let q = self
            .q_norm
            .as_ref()
            .map_or_else(|| q.clone(), |norm| norm.forward(q.clone()));
        let k = self
            .k_norm
            .as_ref()
            .map_or_else(|| k.clone(), |norm| norm.forward(k.clone()));

        let q = rope.apply(q, start);
        let k = rope.apply(k, start);

        let (k_all, v_all) = cache.append(k, v);
        let total = past + seq;

        let group = self.n_heads / self.n_kv_heads;
        let expand_kv = |t: Tensor<4>| -> Tensor<4> {
            if group == 1 {
                return t;
            }
            t.reshape([batch, self.n_kv_heads, 1, total * self.head_dim])
                .repeat_dim(2, group)
                .reshape([batch, self.n_heads, total, self.head_dim])
        };
        let k_all = expand_kv(k_all);
        let v_all = expand_kv(v_all);

        let keys = k_all.swap_dims(2, 3);
        let mut chunks = Vec::new();
        for first in (0..seq).step_by(query_chunk) {
            let end = first.saturating_add(query_chunk).min(seq);
            let count = end - first;
            let queries =
                q.clone()
                    .slice([0..batch, 0..self.n_heads, first..end, 0..self.head_dim]);
            let mut scores = queries
                .matmul(keys.clone())
                .div_scalar((self.head_dim as f32).sqrt());
            if seq > 1 || self.window.is_some() {
                let mask = Tensor::<2, Bool>::from_data(
                    TensorData::new(
                        (first..end)
                            .flat_map(|query| {
                                (0..total).map(move |key| {
                                    key > past + query
                                        || self.window.is_some_and(|window| {
                                            past + query - key.min(past + query) >= window
                                        })
                                })
                            })
                            .collect::<Vec<_>>(),
                        [count, total],
                    ),
                    &device,
                )
                .unsqueeze::<4>()
                .expand([batch, self.n_heads, count, total]);
                scores = scores.mask_fill(mask, f32::NEG_INFINITY);
            }
            let out = softmax(scores, 3)
                .matmul(v_all.clone())
                .swap_dims(1, 2)
                .reshape([batch, count, self.n_heads * self.head_dim]);
            if query_chunk < seq {
                device.sync().map_err(|error| {
                    crate::infer::InferError::Backend(format!(
                        "drain attention query chunk: {error}"
                    ))
                })?;
            }
            chunks.push(out);
        }
        let out = if chunks.len() == 1 {
            chunks.pop().unwrap()
        } else {
            Tensor::cat(chunks, 1)
        };
        Ok(self.o_proj.forward(out))
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{t2, tiny_config};
    use super::*;

    fn rope(config: &DecoderConfig) -> LlamaRotaryEncoding {
        LlamaRotaryEncoding::new(
            config.max_position_embeddings,
            config.head_dim(),
            config.rope_theta,
            &Device::flex(),
        )
    }

    fn attention(config: &DecoderConfig) -> DecoderAttention {
        let dev = Device::flex();
        let h = config.hidden_size;
        let kv = config.kv_heads() * config.head_dim();
        DecoderAttention::from_loaded(
            config,
            t2(h, h, 11, &dev),
            t2(h, kv, 12, &dev),
            t2(h, kv, 13, &dev),
            t2(h, h, 14, &dev),
            &dev,
        )
    }

    #[test]
    fn chunked_queries_match_full_causal_prefill_and_warm_decode() {
        let config = tiny_config();
        let attention = attention(&config);
        let rope = rope(&config);
        let device = Device::flex();
        let x = t2(7, config.hidden_size, 19, &device).reshape([1, 7, config.hidden_size]);
        let next = t2(1, config.hidden_size, 21, &device).reshape([1, 1, config.hidden_size]);
        for chunk in [1, 2, 3, 7] {
            let mut a_cache = LayerKvCache::default();
            let mut b_cache = LayerKvCache::default();
            let a = attention
                .forward_cached(x.clone(), &rope, &mut a_cache, 0)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let b = attention
                .forward_cached_chunked(x.clone(), &rope, &mut b_cache, 0, chunk)
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6),
                "chunk {chunk}"
            );
            let a = attention
                .forward_cached(next.clone(), &rope, &mut a_cache, 7)
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            let b = attention
                .forward_cached_chunked(next.clone(), &rope, &mut b_cache, 7, chunk)
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap();
            assert!(
                a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6),
                "warm chunk {chunk}"
            );
        }
    }

    #[test]
    fn forward_preserves_shape() {
        let config = tiny_config();
        let attn = attention(&config);
        let x = t2(5, config.hidden_size, 99, &Device::flex()).reshape([1, 5, config.hidden_size]);
        let out = attn.forward(x, &rope(&config), 0);
        assert_eq!(out.dims(), [1, 5, config.hidden_size]);
    }

    #[test]
    fn rotary_pairs_split_halves_like_llama() {
        let device = Device::flex();
        let rope = LlamaRotaryEncoding::new(4, 4, 10_000.0, &device);
        let input = Tensor::from_data([[[[1.0, 2.0, 3.0, 4.0]]]], &device);
        let output = rope
            .apply(input, 1)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let angle0 = 1.0_f32;
        let angle1 = 1.0_f32 / 100.0;
        let expected = [
            1.0 * angle0.cos() - 3.0 * angle0.sin(),
            2.0 * angle1.cos() - 4.0 * angle1.sin(),
            3.0 * angle0.cos() + 1.0 * angle0.sin(),
            4.0 * angle1.cos() + 2.0 * angle1.sin(),
        ];
        assert!(
            output
                .iter()
                .zip(expected)
                .all(|(actual, expected)| (actual - expected).abs() < 1.0e-6),
            "split-half rotary mismatch: {output:?}"
        );
    }

    #[test]
    fn causal_mask_blocks_future_positions() {
        let config = tiny_config();
        let attn = attention(&config);
        let dev = Device::flex();
        let h = config.hidden_size;

        let base = t2(5, h, 99, &dev).reshape([1, 5, h]);
        let perturbed = {
            let bump = Tensor::<3>::ones([1, 1, h], &dev);
            let last = base.clone().slice([0..1, 4..5, 0..h]) + bump;
            Tensor::cat(vec![base.clone().slice([0..1, 0..4, 0..h]), last], 1)
        };

        let rope = rope(&config);
        let a = attn
            .forward(base, &rope, 0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let b = perturbed_out(&attn, perturbed, &rope);

        let per_pos = h;
        for pos in 0..4 {
            let (lo, hi) = (pos * per_pos, (pos + 1) * per_pos);
            assert!(
                a[lo..hi]
                    .iter()
                    .zip(&b[lo..hi])
                    .all(|(x, y)| (x - y).abs() < 1.0e-6),
                "position {pos} changed when only the future token moved"
            );
        }
        let (lo, hi) = (4 * per_pos, 5 * per_pos);
        assert!(
            a[lo..hi]
                .iter()
                .zip(&b[lo..hi])
                .any(|(x, y)| (x - y).abs() > 1.0e-6),
            "the perturbed position itself must change"
        );
    }

    fn perturbed_out(
        attn: &DecoderAttention,
        x: Tensor<3>,
        rope: &LlamaRotaryEncoding,
    ) -> Vec<f32> {
        attn.forward(x, rope, 0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()
    }

    #[test]
    fn gqa_matches_mha_with_duplicated_kv_blocks() {
        let dev = Device::flex();
        let mut gqa_cfg = tiny_config();
        gqa_cfg.num_key_value_heads = Some(2);
        let mut mha_cfg = gqa_cfg.clone();
        mha_cfg.num_key_value_heads = Some(4);

        let h = gqa_cfg.hidden_size;
        let hd = gqa_cfg.head_dim();
        let kv_w_gqa = t2(h, 2 * hd, 21, &dev);
        let kv_v_gqa = t2(h, 2 * hd, 22, &dev);
        let dup = |t: &Tensor<2>| -> Tensor<2> {
            let b0 = t.clone().slice([0..h, 0..hd]);
            let b1 = t.clone().slice([0..h, hd..2 * hd]);
            Tensor::cat(vec![b0.clone(), b0, b1.clone(), b1], 1)
        };

        let q_w = t2(h, h, 23, &dev);
        let o_w = t2(h, h, 24, &dev);
        let gqa = DecoderAttention::from_loaded(
            &gqa_cfg,
            q_w.clone(),
            kv_w_gqa.clone(),
            kv_v_gqa.clone(),
            o_w.clone(),
            &dev,
        );
        let mha =
            DecoderAttention::from_loaded(&mha_cfg, q_w, dup(&kv_w_gqa), dup(&kv_v_gqa), o_w, &dev);

        let x = t2(6, h, 30, &dev).reshape([1, 6, h]);
        let rope = rope(&gqa_cfg);
        let a = gqa
            .forward(x.clone(), &rope, 0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let b = mha
            .forward(x, &rope, 0)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1.0e-5),
            "GQA and duplicated-kv MHA diverged"
        );
    }
}

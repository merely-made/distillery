use burn::tensor::{Device, Tensor};
use safetensors::SafeTensors;

use super::config::BertConfig;
use super::loader::{LoaderError, ModelArtifacts};
use super::safetensors_io::{extract_1d, extract_2d};

#[derive(Debug)]
pub struct LoadedEmbeddings {
    pub word: Tensor<2>,
    pub position: Tensor<2>,
    pub token_type: Tensor<2>,
    pub ln_gamma: Tensor<1>,
    pub ln_beta: Tensor<1>,
}

#[derive(Debug)]
pub struct LoadedBertLayer {
    pub q_w: Tensor<2>,
    pub q_b: Tensor<1>,
    pub k_w: Tensor<2>,
    pub k_b: Tensor<1>,
    pub v_w: Tensor<2>,
    pub v_b: Tensor<1>,
    pub attn_out_w: Tensor<2>,
    pub attn_out_b: Tensor<1>,
    pub attn_ln_gamma: Tensor<1>,
    pub attn_ln_beta: Tensor<1>,
    pub inter_w: Tensor<2>,
    pub inter_b: Tensor<1>,
    pub out_w: Tensor<2>,
    pub out_b: Tensor<1>,
    pub out_ln_gamma: Tensor<1>,
    pub out_ln_beta: Tensor<1>,
}

#[derive(Debug)]
pub struct LoadedBert {
    pub config: BertConfig,
    pub embeddings: LoadedEmbeddings,
    pub layers: Vec<LoadedBertLayer>,
}

impl LoadedBert {
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn into_model(&self, device: &Device) -> super::model::BertModel {
        super::model::BertModel::from_loaded(self, device)
    }
}

pub fn extract_all_tensors(
    artifacts: &ModelArtifacts,
    device: &Device,
) -> Result<LoadedBert, LoaderError> {
    let bytes = std::fs::read(&artifacts.weights_path)?;
    extract_all_tensors_from_bytes(&artifacts.config, &bytes, device)
}

pub fn extract_all_tensors_from_bytes(
    config: &super::config::BertConfig,
    weights_bytes: &[u8],
    device: &Device,
) -> Result<LoadedBert, LoaderError> {
    let st = SafeTensors::deserialize(weights_bytes)
        .map_err(|e| LoaderError::InvalidWeights(format!("{e}")))?;
    let cfg = config;
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;

    let view = |name: &str| -> Result<safetensors::tensor::TensorView<'_>, LoaderError> {
        st.tensor(name)
            .map_err(|_| LoaderError::InvalidWeights(format!("missing tensor: {name}")))
    };

    let embeddings = LoadedEmbeddings {
        word: extract_2d(
            &view("embeddings.word_embeddings.weight")?,
            cfg.vocab_size,
            h,
            device,
        )?,
        position: extract_2d(
            &view("embeddings.position_embeddings.weight")?,
            cfg.max_position_embeddings,
            h,
            device,
        )?,
        token_type: extract_2d(
            &view("embeddings.token_type_embeddings.weight")?,
            cfg.type_vocab_size,
            h,
            device,
        )?,
        ln_gamma: extract_1d(&view("embeddings.LayerNorm.weight")?, h, device)?,
        ln_beta: extract_1d(&view("embeddings.LayerNorm.bias")?, h, device)?,
    };

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for i in 0..cfg.num_hidden_layers {
        let p = format!("encoder.layer.{i}");
        let l = LoadedBertLayer {
            q_w: extract_2d(
                &view(&format!("{p}.attention.self.query.weight"))?,
                h,
                h,
                device,
            )?
            .swap_dims(0, 1),
            q_b: extract_1d(&view(&format!("{p}.attention.self.query.bias"))?, h, device)?,
            k_w: extract_2d(
                &view(&format!("{p}.attention.self.key.weight"))?,
                h,
                h,
                device,
            )?
            .swap_dims(0, 1),
            k_b: extract_1d(&view(&format!("{p}.attention.self.key.bias"))?, h, device)?,
            v_w: extract_2d(
                &view(&format!("{p}.attention.self.value.weight"))?,
                h,
                h,
                device,
            )?
            .swap_dims(0, 1),
            v_b: extract_1d(&view(&format!("{p}.attention.self.value.bias"))?, h, device)?,
            attn_out_w: extract_2d(
                &view(&format!("{p}.attention.output.dense.weight"))?,
                h,
                h,
                device,
            )?
            .swap_dims(0, 1),
            attn_out_b: extract_1d(
                &view(&format!("{p}.attention.output.dense.bias"))?,
                h,
                device,
            )?,
            attn_ln_gamma: extract_1d(
                &view(&format!("{p}.attention.output.LayerNorm.weight"))?,
                h,
                device,
            )?,
            attn_ln_beta: extract_1d(
                &view(&format!("{p}.attention.output.LayerNorm.bias"))?,
                h,
                device,
            )?,
            inter_w: extract_2d(
                &view(&format!("{p}.intermediate.dense.weight"))?,
                inter,
                h,
                device,
            )?
            .swap_dims(0, 1),
            inter_b: extract_1d(
                &view(&format!("{p}.intermediate.dense.bias"))?,
                inter,
                device,
            )?,
            out_w: extract_2d(
                &view(&format!("{p}.output.dense.weight"))?,
                h,
                inter,
                device,
            )?
            .swap_dims(0, 1),
            out_b: extract_1d(&view(&format!("{p}.output.dense.bias"))?, h, device)?,
            out_ln_gamma: extract_1d(&view(&format!("{p}.output.LayerNorm.weight"))?, h, device)?,
            out_ln_beta: extract_1d(&view(&format!("{p}.output.LayerNorm.bias"))?, h, device)?,
        };
        layers.push(l);
    }

    Ok(LoadedBert {
        config: cfg.clone(),
        embeddings,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loaded_bert_layer_has_sixteen_tensor_fields() {
        let device = Device::flex();
        let _layer: LoadedBertLayer = LoadedBertLayer {
            q_w: burn::tensor::Tensor::zeros([2, 2], &device),
            q_b: burn::tensor::Tensor::zeros([2], &device),
            k_w: burn::tensor::Tensor::zeros([2, 2], &device),
            k_b: burn::tensor::Tensor::zeros([2], &device),
            v_w: burn::tensor::Tensor::zeros([2, 2], &device),
            v_b: burn::tensor::Tensor::zeros([2], &device),
            attn_out_w: burn::tensor::Tensor::zeros([2, 2], &device),
            attn_out_b: burn::tensor::Tensor::zeros([2], &device),
            attn_ln_gamma: burn::tensor::Tensor::zeros([2], &device),
            attn_ln_beta: burn::tensor::Tensor::zeros([2], &device),
            inter_w: burn::tensor::Tensor::zeros([4, 2], &device),
            inter_b: burn::tensor::Tensor::zeros([4], &device),
            out_w: burn::tensor::Tensor::zeros([2, 4], &device),
            out_b: burn::tensor::Tensor::zeros([2], &device),
            out_ln_gamma: burn::tensor::Tensor::zeros([2], &device),
            out_ln_beta: burn::tensor::Tensor::zeros([2], &device),
        };
    }

    #[test]
    fn loaded_embeddings_has_five_tensor_fields() {
        let device = Device::flex();
        let _emb: LoadedEmbeddings = LoadedEmbeddings {
            word: burn::tensor::Tensor::zeros([10, 4], &device),
            position: burn::tensor::Tensor::zeros([8, 4], &device),
            token_type: burn::tensor::Tensor::zeros([2, 4], &device),
            ln_gamma: burn::tensor::Tensor::zeros([4], &device),
            ln_beta: burn::tensor::Tensor::zeros([4], &device),
        };
    }

    fn tiny_config() -> BertConfig {
        BertConfig {
            vocab_size: 32,
            hidden_size: 8,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            intermediate_size: 16,
            max_position_embeddings: 16,
            type_vocab_size: 2,
            layer_norm_eps: 1.0e-12,
            hidden_act: "gelu".to_string(),
            pad_token_id: 0,
        }
    }

    fn synth_loaded(config: &BertConfig) -> LoadedBert {
        use burn::tensor::{Device, Distribution, Tensor};
        let device = Device::flex();
        let h = config.hidden_size;
        let inter = config.intermediate_size;
        let dist = Distribution::Normal(0.0, 0.02);
        let r1 = |n: usize| Tensor::<1>::random([n], dist, &device);
        let r2 = |a: usize, b: usize| Tensor::<2>::random([a, b], dist, &device);

        let embeddings = LoadedEmbeddings {
            word: r2(config.vocab_size, h),
            position: r2(config.max_position_embeddings, h),
            token_type: r2(config.type_vocab_size, h),
            ln_gamma: Tensor::<1>::ones([h], &device),
            ln_beta: Tensor::<1>::zeros([h], &device),
        };
        let layers = (0..config.num_hidden_layers)
            .map(|_| LoadedBertLayer {
                q_w: r2(h, h),
                q_b: r1(h),
                k_w: r2(h, h),
                k_b: r1(h),
                v_w: r2(h, h),
                v_b: r1(h),
                attn_out_w: r2(h, h),
                attn_out_b: r1(h),
                attn_ln_gamma: Tensor::<1>::ones([h], &device),
                attn_ln_beta: Tensor::<1>::zeros([h], &device),
                inter_w: r2(h, inter),
                inter_b: r1(inter),
                out_w: r2(inter, h),
                out_b: r1(h),
                out_ln_gamma: Tensor::<1>::ones([h], &device),
                out_ln_beta: Tensor::<1>::zeros([h], &device),
            })
            .collect();
        LoadedBert {
            config: config.clone(),
            embeddings,
            layers,
        }
    }

    #[test]
    fn synthesized_loaded_into_model_runs_forward_no_nans() {
        use burn::tensor::{Int, Tensor};
        let device = Device::flex();
        let cfg = tiny_config();
        let loaded = synth_loaded(&cfg);
        let model = loaded.into_model(&device);
        let input_ids: Tensor<2, Int> = Tensor::from_data([[1, 2, 3, 4, 5]], &device);
        let out = model.forward_tokens(input_ids);
        assert_eq!(out.dims(), [1, 5, cfg.hidden_size]);
        let v = out.into_data().try_to_vec::<f32>().unwrap();
        assert!(
            v.iter().all(|x| !x.is_nan() && !x.is_infinite()),
            "BertModel built from LoadedBert produced NaN/Inf — \
             likely a layer-construction bug"
        );
    }

    #[test]
    fn synthesized_loaded_sentence_forward_returns_normalized_vec() {
        use burn::tensor::{Int, Tensor};
        let device = Device::flex();
        let cfg = tiny_config();
        let loaded = synth_loaded(&cfg);
        let model = loaded.into_model(&device);
        let input_ids: Tensor<2, Int> = Tensor::from_data([[1, 2, 3, 4, 5]], &device);
        let out = model.forward_sentence(input_ids, crate::embed::bert::model::Pooling::Mean, true);
        assert_eq!(out.dims(), [1, cfg.hidden_size]);
        let v = out.into_data().try_to_vec::<f32>().unwrap();
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1.0e-4,
            "sentence vector not L2-normalized: norm = {norm}"
        );
    }

    #[test]
    fn synthesized_loaded_is_deterministic_per_input() {
        use burn::tensor::{Int, Tensor};
        let device = Device::flex();
        let cfg = tiny_config();
        let loaded = synth_loaded(&cfg);
        let model = loaded.into_model(&device);
        let input_ids: Tensor<2, Int> = Tensor::from_data([[1, 2, 3]], &device);
        let a = model
            .forward_sentence(
                input_ids.clone(),
                crate::embed::bert::model::Pooling::Mean,
                true,
            )
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let b = model
            .forward_sentence(input_ids, crate::embed::bert::model::Pooling::Mean, true)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(a, b, "same input must produce identical output");
    }
}

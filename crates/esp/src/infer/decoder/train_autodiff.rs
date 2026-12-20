use burn::module::{Module, Param};
use burn::optim::{AdamConfig, GradientsParams, decay::WeightDecayConfig};
use burn::tensor::activation::log_softmax;
use burn::tensor::{Device, Int, Tensor, TensorData};
use tokenizers::Tokenizer;

use super::config::DecoderConfig;
use super::loader::load_decoder_tensors_from_bytes;
use super::lora::{add_delta, dimensions};
use super::model::{DecoderModel, LoadedDecoder};
use super::train::{
    TrainedLoraAdapter, TrainingCase, adapter_config_json_for, det_init, expected_id,
    serialize_adapter_modules,
};
use super::train_autodiff_settings::{AutodiffLoraSettings, TRAINED_PEFT_VERSION_AUTODIFF};
use crate::infer::provider::InferError;

#[derive(Module, Debug)]
struct LoraFactors {
    a: Param<Tensor<2>>,
    b: Param<Tensor<2>>,
}

#[derive(Module, Debug)]
struct LoraFactorSet {
    slots: Vec<LoraFactors>,
}

impl LoraFactorSet {
    fn init(
        config: &DecoderConfig,
        settings: &AutodiffLoraSettings,
        device: &Device,
    ) -> Result<Self, InferError> {
        let rank = usize::from(settings.rank);
        let modules = settings.target_modules.len();
        let mut slots = Vec::with_capacity(config.num_hidden_layers * modules);
        for layer in 0..config.num_hidden_layers {
            for (index, module) in settings.target_modules.iter().enumerate() {
                let (in_features, out_features) = dimensions(config, module)?;
                let a = det_init(rank * in_features, 9000 + layer * modules + index);
                slots.push(LoraFactors {
                    a: Param::from_tensor(Tensor::from_data(
                        TensorData::new(a, [rank, in_features]),
                        device,
                    )),
                    b: Param::from_tensor(Tensor::zeros([out_features, rank], device)),
                });
            }
        }
        Ok(Self { slots })
    }

    fn to_flat_params(&self) -> Vec<f32> {
        let mut params = Vec::new();
        for slot in &self.slots {
            for tensor in [slot.a.val(), slot.b.val()] {
                params.extend(
                    tensor
                        .detach()
                        .into_data()
                        .try_to_vec::<f32>()
                        .expect("LoRA factors are dense f32"),
                );
            }
        }
        params
    }
}

fn compose_model(
    config: &DecoderConfig,
    base: &LoadedDecoder,
    factors: &LoraFactorSet,
    settings: &AutodiffLoraSettings,
    device: &Device,
) -> DecoderModel {
    let mut loaded = base.clone();
    let modules = settings.target_modules.len();
    let scale = settings.scale();
    for (layer, entry) in loaded.layers.iter_mut().enumerate() {
        for (index, module) in settings.target_modules.iter().enumerate() {
            let slot = &factors.slots[layer * modules + index];
            let (a, b) = (slot.a.val(), slot.b.val());
            match module.as_str() {
                "q_proj" => entry.q_w = add_delta(entry.q_w.clone(), a, b, scale),
                "k_proj" => entry.k_w = add_delta(entry.k_w.clone(), a, b, scale),
                "v_proj" => entry.v_w = add_delta(entry.v_w.clone(), a, b, scale),
                "o_proj" => entry.o_w = add_delta(entry.o_w.clone(), a, b, scale),
                other => unreachable!("validate() accepted target module {other:?}"),
            }
        }
    }
    DecoderModel::from_loaded(config.clone(), loaded, device)
}

struct Batch {
    ids: Tensor<2, Int>,
    targets: Tensor<2, Int>,
    batch: usize,
    seq: usize,
}

fn batch_loss(model: &DecoderModel, batch: &Batch) -> Tensor<1> {
    let vocab = model.config().vocab_size;
    let last = model
        .logits(batch.ids.clone(), 0)
        .narrow(1, batch.seq - 1, 1)
        .reshape([batch.batch, vocab]);
    log_softmax(last, 1)
        .gather(1, batch.targets.clone())
        .mean()
        .neg()
}

fn scalar(loss: &Tensor<1>) -> f64 {
    f64::from(
        loss.clone()
            .detach()
            .into_data()
            .try_to_vec::<f32>()
            .expect("loss is a dense f32 scalar")[0],
    )
}

fn detach_base(mut loaded: LoadedDecoder) -> LoadedDecoder {
    loaded.embed_w = loaded.embed_w.detach();
    loaded.final_norm_gamma = loaded.final_norm_gamma.detach();
    loaded.lm_head_w = loaded.lm_head_w.map(Tensor::detach);
    for layer in &mut loaded.layers {
        layer.input_norm_gamma = layer.input_norm_gamma.clone().detach();
        layer.q_w = layer.q_w.clone().detach();
        layer.k_w = layer.k_w.clone().detach();
        layer.v_w = layer.v_w.clone().detach();
        layer.o_w = layer.o_w.clone().detach();
        layer.post_norm_gamma = layer.post_norm_gamma.clone().detach();
        if let super::moe::LoadedMlp::Dense(weights) = &mut layer.mlp {
            weights.detach();
        }
    }
    loaded
}

fn tokenize(
    tokenizer: &Tokenizer,
    cases: &[TrainingCase],
    device: &Device,
) -> Result<Batch, InferError> {
    let mut seq = 0usize;
    let mut ids = Vec::new();
    let mut targets = Vec::new();
    for case in cases {
        targets.push(expected_id(tokenizer, &case.expected_token)? as i32);
        let encoding = tokenizer
            .encode(case.prompt.as_str(), true)
            .map_err(|error| InferError::InvalidRequest(format!("tokenize: {error}")))?;
        let encoded = encoding.get_ids();
        if encoded.is_empty() {
            return Err(InferError::InvalidRequest("empty training prompt".into()));
        }
        if seq == 0 {
            seq = encoded.len();
        } else if encoded.len() != seq {
            return Err(InferError::InvalidRequest(
                "autodiff trainer cases must tokenize to one shared length; \
                 padding with an attention mask is the named follow-on"
                    .into(),
            ));
        }
        ids.extend(encoded.iter().map(|&id| id as i32));
    }
    let batch = cases.len();
    Ok(Batch {
        ids: Tensor::from_data(TensorData::new(ids, [batch, seq]), device),
        targets: Tensor::from_data(TensorData::new(targets, [batch, 1]), device),
        batch,
        seq,
    })
}

pub fn train_peft_lora_autodiff(
    config_bytes: &[u8],
    tokenizer_bytes: &[u8],
    base_weights: &[u8],
    model_id: &str,
    cases: &[TrainingCase],
    settings: &AutodiffLoraSettings,
    device: &Device,
) -> Result<TrainedLoraAdapter, InferError> {
    train_peft_lora_autodiff_controlled(
        config_bytes,
        tokenizer_bytes,
        base_weights,
        model_id,
        cases,
        settings,
        device,
        &mut || Ok(()),
    )
}

pub fn train_peft_lora_autodiff_controlled(
    config_bytes: &[u8],
    tokenizer_bytes: &[u8],
    base_weights: &[u8],
    model_id: &str,
    cases: &[TrainingCase],
    settings: &AutodiffLoraSettings,
    device: &Device,
    check: &mut dyn FnMut() -> Result<(), InferError>,
) -> Result<TrainedLoraAdapter, InferError> {
    check()?;
    settings.validate()?;
    if cases.is_empty() {
        return Err(InferError::InvalidRequest(
            "trainer received no training cases".into(),
        ));
    }
    let config = DecoderConfig::from_json_bytes(config_bytes)?;
    if config.moe.is_some() {
        return Err(InferError::Unsupported { feature: "MoE adapters/training".into(), detail: "expert routing is inference-only; a differentiable routing path needs separate qualification".into() });
    }
    for module in &settings.target_modules {
        dimensions(&config, module)?;
    }
    let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)
        .map_err(|error| InferError::InvalidConfig(format!("tokenizer.json parse: {error}")))?;

    let train_device = if device.is_autodiff() {
        device.clone()
    } else {
        device.clone().autodiff()
    };
    let batch = tokenize(&tokenizer, cases, &train_device)?;
    let base = detach_base(load_decoder_tensors_from_bytes(
        &config,
        base_weights,
        &train_device,
    )?);

    let mut factors = LoraFactorSet::init(&config, settings, &train_device)?;
    let mut adam = AdamConfig::new()
        .with_beta_1(settings.beta1)
        .with_beta_2(settings.beta2)
        .with_epsilon(settings.epsilon)
        .with_weight_decay(
            (settings.weight_decay > 0.0).then(|| WeightDecayConfig::new(settings.weight_decay)),
        )
        .init();

    let mut initial_loss = 0.0f64;
    for step in 0..settings.steps {
        check()?;
        let model = compose_model(&config, &base, &factors, settings, &train_device);
        let loss = batch_loss(&model, &batch);
        if step == 0 {
            initial_loss = scalar(&loss);
            if !initial_loss.is_finite() {
                return Err(InferError::Backend(
                    "training loss is not finite at step 0".into(),
                ));
            }
        }
        let grads = GradientsParams::from_grads(loss.backward(), &factors);
        if grads.is_empty() {
            return Err(InferError::Backend(format!(
                "no LoRA factor received a gradient at step {step}; the composed \
                 weights are not on the autodiff tape"
            )));
        }
        factors = adam.step(settings.learning_rate, factors, grads);
    }

    let trained_loss = scalar(&batch_loss(
        &compose_model(&config, &base, &factors, settings, &train_device),
        &batch,
    ));

    let params = factors.to_flat_params();
    Ok(TrainedLoraAdapter {
        adapter_safetensors: serialize_adapter_modules(
            &config,
            usize::from(settings.rank),
            &settings.target_modules,
            &params,
        ),
        adapter_config_json: adapter_config_json_for(
            model_id,
            TRAINED_PEFT_VERSION_AUTODIFF,
            settings.rank,
            settings.alpha,
            &settings.target_modules,
        ),
        initial_loss,
        trained_loss,
    })
}

#[cfg(test)]
mod tests {
    use super::super::model::tests::det_loaded;
    use super::super::test_support::tiny_config;
    use super::super::train::Objective;
    use super::*;

    fn settings() -> AutodiffLoraSettings {
        AutodiffLoraSettings {
            rank: 1,
            alpha: 8.0,
            target_modules: vec!["v_proj".into()],
            steps: 8,
            learning_rate: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1.0e-8,
            weight_decay: 0.0,
        }
    }

    #[test]
    fn autodiff_gradient_matches_v0_central_difference() {
        let config = tiny_config();
        let inner = Device::flex();
        let train_device = inner.clone().autodiff();
        let settings = settings();
        let module = settings.target_modules[0].clone();
        let (in_features, out_features) = dimensions(&config, &module).unwrap();
        let rank = usize::from(settings.rank);

        let batch_ids: Vec<i32> = vec![1, 5, 9, 2, 7, 3, 11, 4, 6, 8];
        let (batch, seq) = (2usize, 5usize);
        let expected = 7usize;

        let base_inner = detach_base(det_loaded(&config, &inner));
        let objective = Objective {
            config: &config,
            base: &base_inner,
            target_module: &module,
            rank,
            in_features,
            out_features,
            scale: settings.alpha / f32::from(settings.rank),
            batch_ids: batch_ids.clone(),
            batch,
            seq,
            expected_id: expected,
            device: inner.clone(),
        };

        let factors = LoraFactorSet::init(&config, &settings, &train_device).unwrap();
        let base_train = detach_base(det_loaded(&config, &train_device));
        let model = compose_model(&config, &base_train, &factors, &settings, &train_device);
        let batch_tensors = Batch {
            ids: Tensor::from_data(TensorData::new(batch_ids, [batch, seq]), &train_device),
            targets: Tensor::from_data(
                TensorData::new(vec![expected as i32; batch], [batch, 1]),
                &train_device,
            ),
            batch,
            seq,
        };
        let loss = batch_loss(&model, &batch_tensors);
        assert!(
            (scalar(&loss) - objective.loss(&factors.to_flat_params())).abs() < 1.0e-4,
            "the two trainers must agree on the loss before their gradients can be compared"
        );
        let grads = loss.backward();
        let autodiff: Vec<f32> = factors
            .slots
            .iter()
            .flat_map(|slot| {
                let mut values = Vec::new();
                for param in [&slot.a, &slot.b] {
                    values.extend(
                        param
                            .val()
                            .grad(&grads)
                            .expect("every LoRA factor must receive a gradient")
                            .into_data()
                            .try_to_vec::<f32>()
                            .unwrap(),
                    );
                }
                values
            })
            .collect();

        let mut params = factors.to_flat_params();
        assert_eq!(autodiff.len(), params.len());
        let h = 0.01f32;
        let mut worst = 0.0f64;
        for index in 0..params.len() {
            let original = params[index];
            params[index] = original + h;
            let plus = objective.loss(&params);
            params[index] = original - h;
            let minus = objective.loss(&params);
            params[index] = original;
            let finite = (plus - minus) / (2.0 * f64::from(h));
            let error = (f64::from(autodiff[index]) - finite).abs();
            worst = worst.max(error);
            assert!(
                error <= 1.0e-4 + 0.005 * finite.abs(),
                "parameter {index}: autodiff {} vs central difference {finite}",
                autodiff[index]
            );
        }
        println!(
            "gradient check: {} parameters, max error {worst:e}",
            params.len()
        );
    }

    #[test]
    fn factor_set_reproduces_v0_initialization_for_one_module() {
        let config = tiny_config();
        let device = Device::flex().autodiff();
        let settings = settings();
        let factors = LoraFactorSet::init(&config, &settings, &device).unwrap();
        let (in_features, out_features) = dimensions(&config, &settings.target_modules[0]).unwrap();
        let rank = usize::from(settings.rank);
        for layer in 0..config.num_hidden_layers {
            assert_eq!(
                factors.slots[layer]
                    .a
                    .val()
                    .detach()
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap(),
                det_init(rank * in_features, 9000 + layer),
                "layer {layer} A must start where v0 starts"
            );
            assert!(
                factors.slots[layer]
                    .b
                    .val()
                    .detach()
                    .into_data()
                    .try_to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| *value == 0.0),
                "layer {layer} B must start at zero so step zero is the base model"
            );
            assert_eq!(factors.slots[layer].b.val().dims(), [out_features, rank]);
        }
    }
}

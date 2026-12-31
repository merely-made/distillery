use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Mutex;

use super::config::{Config, ConfigError, stages};
use super::front_end::{HOP, SAMPLE_RATE};
use super::loader::LoadError;
use super::vocabulary::Vocabulary;
use super::{Weights, WeightsError};
use crate::audio::weights::TensorSource;
use crate::infer::InferError;
use crate::infer::gguf::{Gguf, Value};

type Metadata = BTreeMap<String, Value>;

pub struct ParakeetGguf {
    pub weights: Weights,
    pub config: Config,
    pub vocabulary: Vocabulary,
}

impl ParakeetGguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LoadError> {
        let file = File::open(path).map_err(WeightsError::Io)?;
        let file = Gguf::open(BufReader::new(file)).map_err(|e| damaged(&e))?;
        let config = config(file.metadata())?;
        let vocabulary = vocabulary(file.metadata())?;
        let names = file
            .tensors()
            .keys()
            .filter_map(|name| Some((transformers_name(name)?, name.clone())))
            .collect();
        let source = Tensors {
            file: Mutex::new(file),
            names,
        };
        Ok(Self {
            weights: Weights::from_source(Box::new(source)),
            config,
            vocabulary,
        })
    }
}

fn damaged(error: &InferError) -> WeightsError {
    WeightsError::Format(error.to_string())
}

struct Tensors {
    file: Mutex<Gguf<BufReader<File>>>,
    names: BTreeMap<String, String>,
}

impl TensorSource for Tensors {
    fn names(&self) -> Vec<String> {
        self.names.keys().cloned().collect()
    }

    fn has(&self, name: &str) -> bool {
        self.names.contains_key(name)
    }

    fn read(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), WeightsError> {
        let missing = || WeightsError::Missing(name.into());
        let stored = self.names.get(name).ok_or_else(missing)?;
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        let info = file.tensors().get(stored).ok_or_else(missing)?;
        let bytes = info.bytes;
        let mut shape: Vec<usize> = info.dims.iter().rev().map(|size| *size as usize).collect();
        if name.contains(".pointwise_conv") && name.ends_with(".weight") && shape.len() == 2 {
            shape.push(1);
        }
        let values = file.read_f32(stored, bytes).map_err(|e| damaged(&e))?;
        Ok((values, shape))
    }
}

const LAYER_PARTS: [(&str, &str); 8] = [
    ("self_attn.linear_q.", "self_attn.q_proj."),
    ("self_attn.linear_k.", "self_attn.k_proj."),
    ("self_attn.linear_v.", "self_attn.v_proj."),
    ("self_attn.linear_out.", "self_attn.o_proj."),
    ("self_attn.linear_pos.", "self_attn.relative_k_proj."),
    ("self_attn.pos_bias_u", "self_attn.bias_u"),
    ("self_attn.pos_bias_v", "self_attn.bias_v"),
    ("conv.batch_norm.", "conv.norm."),
];

const PARTS: [(&str, &str); 6] = [
    ("encoder.pre_encode.conv.", "encoder.subsampling.layers."),
    ("encoder.pre_encode.out.", "encoder.subsampling.linear."),
    ("decoder.prediction.embed.", "decoder.embedding."),
    ("joint.enc.", "encoder_projector."),
    ("joint.pred.", "decoder.decoder_projector."),
    ("joint.joint_net.2.", "joint.head."),
];

fn transformers_name(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("encoder.layers.") {
        let (layer, part) = rest.split_once('.')?;
        let part = LAYER_PARTS
            .iter()
            .find_map(|(from, to)| Some(format!("{to}{}", part.strip_prefix(from)?)))
            .unwrap_or_else(|| part.to_owned());
        return Some(format!("encoder.layers.{layer}.{part}"));
    }
    if let Some(rest) = name.strip_prefix("decoder.prediction.dec_rnn.lstm.") {
        let (gate, kind) = rest.split_once('.')?;
        return Some(format!("decoder.lstm.{kind}_{gate}"));
    }
    PARTS
        .iter()
        .find_map(|(from, to)| Some(format!("{to}{}", name.strip_prefix(from)?)))
}

fn config(metadata: &Metadata) -> Result<Config, ConfigError> {
    let text = |field, expected: &str| {
        let got = metadata.get(field).and_then(Value::as_str);
        expect(field, got, expected)
    };
    let number = |field, expected: f64| {
        let got = metadata.get(field).and_then(|value| {
            let whole = value.as_u64().map(|value| value as f64);
            whole.or_else(|| value.as_f64())
        });
        let got = got.map(|got| {
            let near = (got - expected).abs() <= 1e-6 * expected.abs();
            if near { expected } else { got }
        });
        expect(field, got, expected)
    };
    let flag = |field, expected: bool| {
        let got = metadata.get(field).and_then(Value::as_bool);
        expect(field, got, expected)
    };
    text("asr.head_type", "tdt")?;
    text("asr.encoder.conv_norm", "batch_norm")?;
    text("asr.encoder.att_context_style", "regular")?;
    text("asr.preprocessor.normalize", "per_feature")?;
    flag("asr.preprocessor.hann_periodic", false)?;
    let rate = f64::from(SAMPLE_RATE);
    number("asr.preprocessor.sample_rate", rate)?;
    number("asr.preprocessor.n_fft", 512.0)?;
    number("asr.preprocessor.preemph", 0.97)?;
    number("asr.preprocessor.window_size", 0.025)?;
    number("asr.preprocessor.window_stride", HOP as f64 / rate)?;

    let count = |field: &str| {
        metadata
            .get(field)
            .and_then(Value::as_u64)
            .filter(|value| *value > 0)
            .map(|value| value as usize)
            .ok_or_else(|| ConfigError::Missing(field.into()))
    };
    let decoder_hidden = count("asr.rnnt.pred_hidden")?;
    let vocab = count("asr.rnnt.vocab_size")?;
    number("asr.rnnt.joint_dim", decoder_hidden as f64)?;
    number("asr.rnnt.pred_embed_dim", decoder_hidden as f64)?;
    number("asr.rnnt.blank_id", (vocab - 1) as f64)?;
    let durations = metadata
        .get("asr.tdt.durations")
        .and_then(Value::as_array)
        .and_then(|list| {
            list.iter()
                .map(|value| value.as_u64().map(|value| value as usize))
                .collect::<Option<Vec<_>>>()
        })
        .ok_or_else(|| ConfigError::Missing("asr.tdt.durations".into()))?;
    let config = Config {
        mel_bins: count("asr.encoder.feat_in")?,
        hidden: count("asr.encoder.d_model")?,
        heads: count("asr.encoder.n_heads")?,
        intermediate: count("asr.encoder.d_ff")?,
        layers: count("asr.encoder.n_layers")?,
        conv_kernel: count("asr.encoder.conv_kernel_size")?,
        subsampling_channels: count("asr.encoder.subsampling_conv_channels")?,
        subsampling_stages: stages(count("asr.encoder.subsampling_factor")?)?,
        scale_input: metadata
            .get("asr.encoder.xscaling")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        vocab,
        decoder_hidden,
        decoder_layers: count("asr.rnnt.pred_num_layers")?,
        durations,
    };
    config.check()?;
    Ok(config)
}

fn expect<T: PartialEq + std::fmt::Debug>(
    field: &'static str,
    got: Option<T>,
    expected: T,
) -> Result<(), ConfigError> {
    let got = got.ok_or_else(|| ConfigError::Missing(field.into()))?;
    if got == expected {
        Ok(())
    } else {
        Err(ConfigError::Unsupported {
            field,
            got: format!("{got:?}"),
            expected: format!("{expected:?}"),
        })
    }
}

fn vocabulary(metadata: &Metadata) -> Result<Vocabulary, ConfigError> {
    metadata
        .get("asr.tokenizer.vocab")
        .and_then(Value::as_array)
        .and_then(|list| {
            list.iter()
                .map(|piece| piece.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()
        })
        .map(Vocabulary::new)
        .ok_or_else(|| ConfigError::Missing("asr.tokenizer.vocab".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_names_become_the_names_the_model_reads() {
        for (stored, read) in [
            (
                "encoder.pre_encode.conv.5.weight",
                Some("encoder.subsampling.layers.5.weight"),
            ),
            (
                "encoder.pre_encode.out.bias",
                Some("encoder.subsampling.linear.bias"),
            ),
            (
                "encoder.layers.11.self_attn.linear_pos.weight",
                Some("encoder.layers.11.self_attn.relative_k_proj.weight"),
            ),
            (
                "encoder.layers.3.self_attn.pos_bias_v",
                Some("encoder.layers.3.self_attn.bias_v"),
            ),
            (
                "encoder.layers.3.conv.batch_norm.running_var",
                Some("encoder.layers.3.conv.norm.running_var"),
            ),
            (
                "encoder.layers.3.norm_out.weight",
                Some("encoder.layers.3.norm_out.weight"),
            ),
            (
                "decoder.prediction.dec_rnn.lstm.hh_l1.bias",
                Some("decoder.lstm.bias_hh_l1"),
            ),
            ("joint.pred.bias", Some("decoder.decoder_projector.bias")),
            ("joint.joint_net.2.weight", Some("joint.head.weight")),
            ("preprocessor.fb", None),
            ("encoder.pos_enc.pe", None),
        ] {
            assert_eq!(transformers_name(stored).as_deref(), read, "{stored}");
        }
    }

    fn published() -> Metadata {
        let text = |value: &str| Value::String(value.into());
        [
            ("asr.head_type", text("tdt")),
            ("asr.encoder.conv_norm", text("batch_norm")),
            ("asr.encoder.att_context_style", text("regular")),
            ("asr.encoder.conv_kernel_size", Value::Unsigned(9)),
            ("asr.encoder.d_ff", Value::Unsigned(4096)),
            ("asr.encoder.d_model", Value::Unsigned(1024)),
            ("asr.encoder.feat_in", Value::Unsigned(128)),
            ("asr.encoder.n_heads", Value::Unsigned(8)),
            ("asr.encoder.n_layers", Value::Unsigned(24)),
            (
                "asr.encoder.subsampling_conv_channels",
                Value::Unsigned(256),
            ),
            ("asr.encoder.subsampling_factor", Value::Unsigned(8)),
            ("asr.encoder.xscaling", Value::Bool(false)),
            ("asr.preprocessor.normalize", text("per_feature")),
            ("asr.preprocessor.hann_periodic", Value::Bool(false)),
            ("asr.preprocessor.sample_rate", Value::Unsigned(16_000)),
            ("asr.preprocessor.n_fft", Value::Unsigned(512)),
            ("asr.preprocessor.preemph", Value::Float(f64::from(0.97f32))),
            (
                "asr.preprocessor.window_size",
                Value::Float(f64::from(0.025f32)),
            ),
            (
                "asr.preprocessor.window_stride",
                Value::Float(f64::from(0.01f32)),
            ),
            ("asr.rnnt.blank_id", Value::Unsigned(8192)),
            ("asr.rnnt.joint_dim", Value::Unsigned(640)),
            ("asr.rnnt.pred_embed_dim", Value::Unsigned(640)),
            ("asr.rnnt.pred_hidden", Value::Unsigned(640)),
            ("asr.rnnt.pred_num_layers", Value::Unsigned(2)),
            ("asr.rnnt.vocab_size", Value::Unsigned(8193)),
            (
                "asr.tdt.durations",
                Value::Array((0..5).map(Value::Signed).collect()),
            ),
        ]
        .map(|(key, value)| (key.to_owned(), value))
        .into()
    }

    #[test]
    fn the_published_settings_are_the_published_config() {
        let json = Config::from_json(super::super::config::tests::V3).expect("reads");
        assert_eq!(config(&published()).expect("reads"), json);
    }

    #[test]
    fn other_settings_are_refused_by_name() {
        let changed = |key: &str, value: Value| {
            let mut metadata = published();
            metadata.insert(key.into(), value);
            config(&metadata).expect_err(key).to_string()
        };
        for (key, value) in [
            ("asr.head_type", Value::String("rnnt".into())),
            ("asr.preprocessor.window_stride", Value::Float(0.02)),
            ("asr.preprocessor.hann_periodic", Value::Bool(true)),
            ("asr.rnnt.joint_dim", Value::Unsigned(512)),
        ] {
            assert!(changed(key, value).contains(key));
        }
        let mut metadata = published();
        metadata.remove("asr.encoder.d_model");
        assert!(
            matches!(config(&metadata), Err(ConfigError::Missing(key)) if key == "asr.encoder.d_model")
        );
    }
}

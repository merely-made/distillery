use std::path::Path;

use serde_json::Value;

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read the config: {0}")]
    Io(#[from] std::io::Error),
    #[error("the config is not JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("the config has no usable {0}")]
    Missing(String),
    #[error("{field} is {got}, and this port reads only {expected}")]
    Unsupported {
        field: &'static str,
        got: String,
        expected: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub mel_bins: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub conv_kernel: usize,
    pub subsampling_channels: usize,
    pub subsampling_stages: usize,
    pub scale_input: bool,
    pub vocab: usize,
    pub decoder_hidden: usize,
    pub decoder_layers: usize,
    pub durations: Vec<usize>,
}

impl Config {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    pub fn from_json(json: &str) -> Result<Self, ConfigError> {
        let root: Value = serde_json::from_str(json)?;
        let encoder = &root["encoder_config"];
        expect("model_type", &root["model_type"], "parakeet_tdt")?;
        expect("hidden_act", &root["hidden_act"], "relu")?;
        expect("encoder_config.hidden_act", &encoder["hidden_act"], "silu")?;
        expect(
            "encoder_config.subsampling_conv_kernel_size",
            &encoder["subsampling_conv_kernel_size"],
            3,
        )?;
        expect(
            "encoder_config.subsampling_conv_stride",
            &encoder["subsampling_conv_stride"],
            2,
        )?;
        let factor = count(encoder, "subsampling_factor")?;
        let vocab = count(&root, "vocab_size")?;
        expect("blank_token_id", &root["blank_token_id"], vocab - 1)?;
        let durations = root["durations"]
            .as_array()
            .and_then(|list| {
                list.iter()
                    .map(|value| value.as_u64().map(|value| value as usize))
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| ConfigError::Missing("durations".into()))?;
        let config = Self {
            mel_bins: count(encoder, "num_mel_bins")?,
            hidden: count(encoder, "hidden_size")?,
            heads: count(encoder, "num_attention_heads")?,
            intermediate: count(encoder, "intermediate_size")?,
            layers: count(encoder, "num_hidden_layers")?,
            conv_kernel: count(encoder, "conv_kernel_size")?,
            subsampling_channels: count(encoder, "subsampling_conv_channels")?,
            subsampling_stages: stages(factor)?,
            scale_input: encoder["scale_input"].as_bool().unwrap_or(false),
            vocab,
            decoder_hidden: count(&root, "decoder_hidden_size")?,
            decoder_layers: count(&root, "num_decoder_layers")?,
            durations,
        };
        config.check()?;
        Ok(config)
    }

    pub(super) fn check(&self) -> Result<(), ConfigError> {
        let unsupported = |field, got: String, expected: &str| {
            Err(ConfigError::Unsupported {
                field,
                got,
                expected: expected.into(),
            })
        };
        if !self.hidden.is_multiple_of(2) || !self.hidden.is_multiple_of(self.heads) {
            return unsupported(
                "hidden_size",
                self.hidden.to_string(),
                "an even multiple of the head count",
            );
        }
        if self.conv_kernel.is_multiple_of(2) {
            return unsupported(
                "conv_kernel_size",
                self.conv_kernel.to_string(),
                "an odd size",
            );
        }
        if self.vocab < 2 {
            return unsupported("vocab_size", self.vocab.to_string(), "two tokens or more");
        }
        if !self.durations.iter().any(|frames| *frames > 0) {
            return unsupported(
                "durations",
                format!("{:?}", self.durations),
                "a list with a positive duration",
            );
        }
        Ok(())
    }

    #[must_use]
    pub fn blank(&self) -> usize {
        self.vocab - 1
    }

    #[must_use]
    pub fn subsampling_factor(&self) -> usize {
        1 << self.subsampling_stages
    }

    pub(super) fn subsampled_mels(&self) -> usize {
        self.mel_bins.div_ceil(self.subsampling_factor())
    }
}

pub(super) fn stages(factor: usize) -> Result<usize, ConfigError> {
    if factor >= 2 && factor.is_power_of_two() {
        Ok(factor.trailing_zeros() as usize)
    } else {
        Err(ConfigError::Unsupported {
            field: "subsampling_factor",
            got: factor.to_string(),
            expected: "a power of two from 2".into(),
        })
    }
}

fn count(section: &Value, key: &str) -> Result<usize, ConfigError> {
    section[key]
        .as_u64()
        .filter(|value| *value > 0)
        .map(|value| value as usize)
        .ok_or_else(|| ConfigError::Missing(key.into()))
}

fn expect(field: &'static str, got: &Value, expected: impl Into<Value>) -> Result<(), ConfigError> {
    let expected = expected.into();
    if *got == expected {
        Ok(())
    } else {
        Err(ConfigError::Unsupported {
            field,
            got: got.to_string(),
            expected: expected.to_string(),
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(crate) const V3: &str = r#"{
        "blank_token_id": 8192, "decoder_hidden_size": 640,
        "durations": [0, 1, 2, 3, 4], "hidden_act": "relu",
        "model_type": "parakeet_tdt", "num_decoder_layers": 2, "vocab_size": 8193,
        "encoder_config": {
            "conv_kernel_size": 9, "hidden_act": "silu", "hidden_size": 1024,
            "intermediate_size": 4096, "num_attention_heads": 8,
            "num_hidden_layers": 24, "num_mel_bins": 128, "scale_input": false,
            "subsampling_conv_channels": 256, "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2, "subsampling_factor": 8
        }
    }"#;

    #[test]
    fn the_published_config_reads() {
        let config = Config::from_json(V3).expect("reads");
        assert_eq!(config.blank(), 8192);
        assert_eq!(config.subsampling_factor(), 8);
        assert_eq!(config.subsampled_mels(), 16);
        assert_eq!((config.hidden, config.heads, config.layers), (1024, 8, 24));
        assert_eq!(config.durations, [0, 1, 2, 3, 4]);
    }

    #[test]
    fn another_model_is_refused() {
        for (from, to) in [
            ("parakeet_tdt", "parakeet_ctc"),
            (
                "\"subsampling_conv_stride\": 2",
                "\"subsampling_conv_stride\": 4",
            ),
            ("\"subsampling_factor\": 8", "\"subsampling_factor\": 6"),
            ("\"blank_token_id\": 8192", "\"blank_token_id\": 0"),
            ("\"conv_kernel_size\": 9", "\"conv_kernel_size\": 8"),
            ("[0, 1, 2, 3, 4]", "[0]"),
        ] {
            assert!(V3.contains(from), "{from}");
            assert!(
                matches!(
                    Config::from_json(&V3.replace(from, to)),
                    Err(ConfigError::Unsupported { .. })
                ),
                "{to}"
            );
        }
        assert!(matches!(
            Config::from_json(&V3.replace("\"num_mel_bins\": 128", "\"num_mel_bins\": 0")),
            Err(ConfigError::Missing(_))
        ));
    }
}

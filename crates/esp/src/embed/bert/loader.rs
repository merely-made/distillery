use std::path::{Path, PathBuf};

use safetensors::SafeTensors;

use super::config::BertConfig;
use super::tokenizer::BertTokenizer;
use crate::embed::provider::EmbedError;
use burn::tensor::Device;

#[derive(Debug)]
pub enum LoaderError {
    MissingFile(PathBuf),
    InvalidConfig(String),
    InvalidTokenizer(String),
    InvalidWeights(String),
    Io(std::io::Error),
    WeightLoadingNotImplemented,
}

impl From<std::io::Error> for LoaderError {
    fn from(e: std::io::Error) -> Self {
        LoaderError::Io(e)
    }
}

impl From<LoaderError> for EmbedError {
    fn from(e: LoaderError) -> Self {
        EmbedError::Backend(format!("loader error: {e:?}"))
    }
}

#[derive(Debug)]
pub struct ModelArtifacts {
    pub config: BertConfig,
    pub tokenizer: BertTokenizer,
    pub weights_path: PathBuf,
    pub tensor_names: Vec<String>,
}

pub fn load_artifacts(model_dir: impl AsRef<Path>) -> Result<ModelArtifacts, LoaderError> {
    let dir = model_dir.as_ref();
    let config_path = dir.join("config.json");
    let tokenizer_path = dir.join("tokenizer.json");
    let weights_path = dir.join("model.safetensors");

    if !config_path.exists() {
        return Err(LoaderError::MissingFile(config_path));
    }
    if !tokenizer_path.exists() {
        return Err(LoaderError::MissingFile(tokenizer_path));
    }
    if !weights_path.exists() {
        return Err(LoaderError::MissingFile(weights_path));
    }

    let config_bytes = std::fs::read(&config_path)?;
    let tokenizer_bytes = std::fs::read(&tokenizer_path)?;
    let weights_bytes = std::fs::read(&weights_path)?;

    artifacts_from_bytes_with_weights_path(
        &config_bytes,
        &tokenizer_bytes,
        &weights_bytes,
        weights_path,
    )
}

pub fn artifacts_from_bytes(
    config_bytes: &[u8],
    tokenizer_bytes: &[u8],
    weights_bytes: &[u8],
) -> Result<ModelArtifacts, LoaderError> {
    artifacts_from_bytes_with_weights_path(
        config_bytes,
        tokenizer_bytes,
        weights_bytes,
        PathBuf::new(),
    )
}

fn artifacts_from_bytes_with_weights_path(
    config_bytes: &[u8],
    tokenizer_bytes: &[u8],
    weights_bytes: &[u8],
    weights_path: PathBuf,
) -> Result<ModelArtifacts, LoaderError> {
    let config: BertConfig = serde_json::from_slice(config_bytes)
        .map_err(|e| LoaderError::InvalidConfig(format!("{e}")))?;

    let tokenizer = BertTokenizer::from_bytes(
        tokenizer_bytes,
        config.max_position_embeddings,
        config.pad_token_id as u32,
    )
    .map_err(|e| match e {
        EmbedError::InvalidConfig(msg) => LoaderError::InvalidTokenizer(msg),
        other => LoaderError::InvalidTokenizer(format!("{other:?}")),
    })?;

    let safetensors = SafeTensors::deserialize(weights_bytes)
        .map_err(|e| LoaderError::InvalidWeights(format!("{e}")))?;
    let tensor_names = safetensors.names().into_iter().map(String::from).collect();

    Ok(ModelArtifacts {
        config,
        tokenizer,
        weights_path,
        tensor_names,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

pub fn expected_tensors(config: &BertConfig) -> Vec<TensorSpec> {
    let h = config.hidden_size;
    let inter = config.intermediate_size;
    let mut out = vec![
        TensorSpec {
            name: "embeddings.word_embeddings.weight".to_string(),
            shape: vec![config.vocab_size, h],
        },
        TensorSpec {
            name: "embeddings.position_embeddings.weight".to_string(),
            shape: vec![config.max_position_embeddings, h],
        },
        TensorSpec {
            name: "embeddings.token_type_embeddings.weight".to_string(),
            shape: vec![config.type_vocab_size, h],
        },
        TensorSpec {
            name: "embeddings.LayerNorm.weight".to_string(),
            shape: vec![h],
        },
        TensorSpec {
            name: "embeddings.LayerNorm.bias".to_string(),
            shape: vec![h],
        },
    ];
    for i in 0..config.num_hidden_layers {
        let p = format!("encoder.layer.{i}");
        for proj in ["query", "key", "value"] {
            out.push(TensorSpec {
                name: format!("{p}.attention.self.{proj}.weight"),
                shape: vec![h, h],
            });
            out.push(TensorSpec {
                name: format!("{p}.attention.self.{proj}.bias"),
                shape: vec![h],
            });
        }
        out.push(TensorSpec {
            name: format!("{p}.attention.output.dense.weight"),
            shape: vec![h, h],
        });
        out.push(TensorSpec {
            name: format!("{p}.attention.output.dense.bias"),
            shape: vec![h],
        });
        out.push(TensorSpec {
            name: format!("{p}.attention.output.LayerNorm.weight"),
            shape: vec![h],
        });
        out.push(TensorSpec {
            name: format!("{p}.attention.output.LayerNorm.bias"),
            shape: vec![h],
        });
        out.push(TensorSpec {
            name: format!("{p}.intermediate.dense.weight"),
            shape: vec![inter, h],
        });
        out.push(TensorSpec {
            name: format!("{p}.intermediate.dense.bias"),
            shape: vec![inter],
        });
        out.push(TensorSpec {
            name: format!("{p}.output.dense.weight"),
            shape: vec![h, inter],
        });
        out.push(TensorSpec {
            name: format!("{p}.output.dense.bias"),
            shape: vec![h],
        });
        out.push(TensorSpec {
            name: format!("{p}.output.LayerNorm.weight"),
            shape: vec![h],
        });
        out.push(TensorSpec {
            name: format!("{p}.output.LayerNorm.bias"),
            shape: vec![h],
        });
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
pub enum ValidationIssue {
    Missing(String),
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    UnsupportedDtype {
        name: String,
        actual: String,
    },
}

pub fn validate_weights(artifacts: &ModelArtifacts) -> Result<Vec<ValidationIssue>, LoaderError> {
    let bytes = std::fs::read(&artifacts.weights_path)?;
    validate_weights_from_bytes(&artifacts.config, &bytes)
}

pub fn validate_weights_from_bytes(
    config: &BertConfig,
    weights_bytes: &[u8],
) -> Result<Vec<ValidationIssue>, LoaderError> {
    let safetensors = SafeTensors::deserialize(weights_bytes)
        .map_err(|e| LoaderError::InvalidWeights(format!("{e}")))?;

    let expected = expected_tensors(config);
    let mut issues = Vec::new();
    for spec in &expected {
        let view = match safetensors.tensor(&spec.name) {
            Ok(v) => v,
            Err(_) => {
                issues.push(ValidationIssue::Missing(spec.name.clone()));
                continue;
            },
        };
        let actual_shape: Vec<usize> = view.shape().to_vec();
        if actual_shape != spec.shape {
            issues.push(ValidationIssue::ShapeMismatch {
                name: spec.name.clone(),
                expected: spec.shape.clone(),
                actual: actual_shape,
            });
        }
        if !matches!(
            view.dtype(),
            safetensors::tensor::Dtype::F32 | safetensors::tensor::Dtype::F16
        ) {
            issues.push(ValidationIssue::UnsupportedDtype {
                name: spec.name.clone(),
                actual: format!("{:?}", view.dtype()),
            });
        }
    }
    Ok(issues)
}

pub fn load_into_model(
    artifacts: &ModelArtifacts,
    device: &Device,
) -> Result<super::model::BertModel, LoaderError> {
    let bytes = std::fs::read(&artifacts.weights_path)?;
    load_into_model_from_bytes(&artifacts.config, &bytes, device)
}

pub fn load_into_model_from_bytes(
    config: &BertConfig,
    weights_bytes: &[u8],
    device: &Device,
) -> Result<super::model::BertModel, LoaderError> {
    let issues = validate_weights_from_bytes(config, weights_bytes)?;
    if !issues.is_empty() {
        return Err(LoaderError::InvalidWeights(format!(
            "weights file does not match config — {} issues: {:?}",
            issues.len(),
            issues.iter().take(5).collect::<Vec<_>>()
        )));
    }
    let loaded = super::loaded::extract_all_tensors_from_bytes(config, weights_bytes, device)?;
    Ok(loaded.into_model(device))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::bert::config::MINILM_L6_V2;

    fn minilm_config() -> BertConfig {
        let mut c = MINILM_L6_V2.clone();
        c.hidden_act = "gelu".to_string();
        c
    }

    #[test]
    fn missing_directory_returns_missing_file() {
        let result = load_artifacts("/nonexistent/path/to/model");
        assert!(matches!(result, Err(LoaderError::MissingFile(_))));
    }

    #[test]
    fn loader_error_implements_into_embed_error() {
        let _e: EmbedError = LoaderError::WeightLoadingNotImplemented.into();
    }

    #[test]
    fn expected_tensors_count_matches_minilm_l6() {
        let specs = expected_tensors(&minilm_config());
        assert_eq!(specs.len(), 5 + 6 * 16);
    }

    #[test]
    fn expected_tensors_includes_canonical_names() {
        let specs = expected_tensors(&minilm_config());
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"embeddings.word_embeddings.weight"));
        assert!(names.contains(&"embeddings.LayerNorm.bias"));
        assert!(names.contains(&"encoder.layer.0.attention.self.query.weight"));
        assert!(names.contains(&"encoder.layer.5.output.LayerNorm.bias"));
    }

    #[test]
    fn expected_tensors_word_embedding_shape() {
        let specs = expected_tensors(&minilm_config());
        let word_emb = specs
            .iter()
            .find(|s| s.name == "embeddings.word_embeddings.weight")
            .unwrap();
        assert_eq!(word_emb.shape, vec![30_522, 384]);
    }

    #[test]
    fn expected_tensors_attention_qkv_shapes_match_hidden() {
        let specs = expected_tensors(&minilm_config());
        let qkv: Vec<&TensorSpec> = specs
            .iter()
            .filter(|s| {
                s.name.starts_with("encoder.layer.0.attention.self.") && s.name.ends_with(".weight")
            })
            .collect();
        assert_eq!(qkv.len(), 3);
        for spec in qkv {
            assert_eq!(spec.shape, vec![384, 384]);
        }
    }

    #[test]
    fn expected_tensors_intermediate_shape_is_inter_x_hidden() {
        let specs = expected_tensors(&minilm_config());
        let inter = specs
            .iter()
            .find(|s| s.name == "encoder.layer.0.intermediate.dense.weight")
            .unwrap();
        assert_eq!(inter.shape, vec![1536, 384]);
    }

    #[test]
    fn expected_tensors_output_dense_shape_contracts() {
        let specs = expected_tensors(&minilm_config());
        let out_dense = specs
            .iter()
            .find(|s| s.name == "encoder.layer.0.output.dense.weight")
            .unwrap();
        assert_eq!(out_dense.shape, vec![384, 1536]);
    }
}

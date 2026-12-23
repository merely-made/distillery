use std::path::Path;

use super::config::{Config, ConfigError};
use super::gguf::ParakeetGguf;
use super::model::Parakeet;
use super::vocabulary::{Vocabulary, VocabularyError};
use super::{Device, ModelFile, Weights, WeightsError};

const WEIGHTS: &str = "weights";
const CONFIG: &str = "config";
const TOKENIZER: &str = "tokenizer";

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LoadError {
    #[error("no file with the role `{role}` was given")]
    MissingFile { role: &'static str },
    #[error("the vocabulary has {pieces} pieces and the model scores {tokens} and the blank")]
    Vocabulary { pieces: usize, tokens: usize },
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    Tokenizer(#[from] VocabularyError),
    #[error(transparent)]
    Weights(#[from] WeightsError),
}

impl Parakeet {
    pub fn open(files: &[ModelFile<'_>], device: &Device) -> Result<Self, LoadError> {
        let path = file(files, WEIGHTS)?;
        if path.extension().is_some_and(|e| e == "gguf") {
            let ParakeetGguf {
                weights,
                config,
                vocabulary,
            } = ParakeetGguf::open(path)?;
            Self::load(&weights, config, vocabulary, device)
        } else {
            let config = Config::open(file(files, CONFIG)?)?;
            let vocabulary = Vocabulary::open(file(files, TOKENIZER)?)?;
            Self::load(&Weights::open(path)?, config, vocabulary, device)
        }
    }
}

fn file<'a>(files: &[ModelFile<'a>], role: &'static str) -> Result<&'a Path, LoadError> {
    files
        .iter()
        .find(|file| file.role == role)
        .map(|file| file.path)
        .ok_or(LoadError::MissingFile { role })
}

use std::path::Path;

use serde_json::Value;

pub(super) const WORD_MARK: char = '\u{2581}';

#[derive(Debug, thiserror::Error)]
pub enum VocabularyError {
    #[error("cannot read the tokenizer: {0}")]
    Io(#[from] std::io::Error),
    #[error("the tokenizer is not JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("the tokenizer has no usable vocabulary: {0}")]
    Format(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vocabulary {
    pieces: Vec<String>,
}

impl Vocabulary {
    #[must_use]
    pub fn new(pieces: Vec<String>) -> Self {
        Self { pieces }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, VocabularyError> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    pub fn from_json(json: &str) -> Result<Self, VocabularyError> {
        let format = |what: &str| VocabularyError::Format(what.into());
        let root: Value = serde_json::from_str(json)?;
        let vocab = &root["model"]["vocab"];
        let mut pairs: Vec<(usize, String)> = match vocab {
            Value::Object(map) => map
                .iter()
                .map(|(piece, id)| Some((id.as_u64()? as usize, piece.clone())))
                .collect::<Option<_>>(),
            Value::Array(list) => list
                .iter()
                .enumerate()
                .map(|(id, entry)| Some((id, entry[0].as_str()?.to_owned())))
                .collect(),
            _ => None,
        }
        .ok_or_else(|| format("model.vocab is neither a map nor a list of pieces"))?;
        for added in root["added_tokens"].as_array().into_iter().flatten() {
            let pair = added["id"].as_u64().zip(added["content"].as_str());
            let (id, piece) = pair.ok_or_else(|| format("an added token has no id"))?;
            pairs.push((id as usize, piece.to_owned()));
        }
        pairs.sort();
        pairs.dedup();
        if pairs.is_empty() || pairs.iter().enumerate().any(|(at, (id, _))| at != *id) {
            return Err(format("the ids are not 0 to the last, once each"));
        }
        Ok(Self::new(
            pairs.into_iter().map(|(_, piece)| piece).collect(),
        ))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    #[must_use]
    pub fn piece(&self, id: usize) -> Option<&str> {
        self.pieces.get(id).map(String::as_str)
    }

    #[must_use]
    pub fn spoken(&self, id: usize) -> Option<&str> {
        self.piece(id)
            .filter(|piece| piece.len() < 3 || !piece.starts_with('<') || !piece.ends_with('>'))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_vocabulary_shapes_read() {
        let map = r#"{"model": {"vocab": {"b": 1, "<unk>": 0, "▁a": 2}}}"#;
        let list = r#"{"added_tokens": [{"id": 0, "content": "<unk>"}],
            "model": {"vocab": [["<unk>", 0.0], ["b", -1.0], ["▁a", -2.0]]}}"#;
        let read = Vocabulary::from_json(map).expect("a map");
        assert_eq!(read, Vocabulary::from_json(list).expect("a list"));
        assert_eq!((read.len(), read.piece(2)), (3, Some("▁a")));
        assert_eq!((read.spoken(0), read.spoken(1)), (None, Some("b")));
    }

    #[test]
    fn a_gap_or_a_clash_is_refused() {
        for json in [
            r#"{"model": {"vocab": {"a": 0, "b": 2}}}"#,
            r#"{"model": {"vocab": {"a": 0, "b": 0}}}"#,
            r#"{"model": {}}"#,
        ] {
            assert!(matches!(
                Vocabulary::from_json(json),
                Err(VocabularyError::Format(_))
            ));
        }
    }
}

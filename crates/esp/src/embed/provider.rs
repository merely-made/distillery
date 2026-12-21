use serde::{Deserialize, Serialize};

use crate::embed::sparse::SparseVector;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimilarityMetric {
    Cosine,
    Euclidean,
    DotProduct,
}

impl SimilarityMetric {
    pub fn higher_is_better(self) -> bool {
        matches!(self, Self::Cosine | Self::DotProduct)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum EmbedError {
    InputTooLong { length: usize, limit: usize },
    ModelNotLoaded,
    Backend(String),
    InvalidConfig(String),
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EmbedError::InputTooLong { length, limit } => {
                write!(f, "input too long: {length} > {limit}")
            }
            EmbedError::ModelNotLoaded => write!(f, "model not loaded"),
            EmbedError::Backend(msg) => write!(f, "backend: {msg}"),
            EmbedError::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
        }
    }
}

impl std::error::Error for EmbedError {}

pub trait EmbeddingProvider: Send + Sync {
    #[cfg(feature = "persistence")]
    fn compatibility_space(&self) -> Option<eidetic::models::embedding::EmbeddingSpaceV1> {
        None
    }

    fn dimensions(&self) -> usize;

    fn metric(&self) -> SimilarityMetric;

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError>;

    fn embed_one(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        let mut out = self.embed(&[text])?;
        out.pop().ok_or_else(|| {
            EmbedError::Backend("provider returned no vectors for one input".to_string())
        })
    }

    fn embed_sparse(&self, texts: &[&str]) -> Option<Result<Vec<SparseVector>, EmbedError>> {
        let _ = texts;
        None
    }
}

impl EmbeddingProvider for Box<dyn EmbeddingProvider> {
    #[cfg(feature = "persistence")]
    fn compatibility_space(&self) -> Option<eidetic::models::embedding::EmbeddingSpaceV1> {
        (**self).compatibility_space()
    }

    fn dimensions(&self) -> usize {
        (**self).dimensions()
    }

    fn metric(&self) -> SimilarityMetric {
        (**self).metric()
    }

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        (**self).embed(texts)
    }

    fn embed_one(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
        (**self).embed_one(text)
    }

    fn embed_sparse(&self, texts: &[&str]) -> Option<Result<Vec<SparseVector>, EmbedError>> {
        (**self).embed_sparse(texts)
    }
}

impl<P: EmbeddingProvider + ?Sized> EmbeddingProvider for std::sync::Arc<P> {
    fn dimensions(&self) -> usize {
        (**self).dimensions()
    }
    fn metric(&self) -> SimilarityMetric {
        (**self).metric()
    }
    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        (**self).embed(texts)
    }
    fn embed_sparse(&self, texts: &[&str]) -> Option<Result<Vec<SparseVector>, EmbedError>> {
        (**self).embed_sparse(texts)
    }
    #[cfg(feature = "persistence")]
    fn compatibility_space(&self) -> Option<eidetic::models::embedding::EmbeddingSpaceV1> {
        (**self).compatibility_space()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::LexicalEmbeddingProvider;

    #[test]
    fn a_boxed_provider_satisfies_the_seam() {
        let boxed: Box<dyn EmbeddingProvider> =
            Box::new(LexicalEmbeddingProvider::new(64).unwrap());
        assert_eq!(boxed.dimensions(), 64);
        assert_eq!(boxed.metric(), SimilarityMetric::Cosine);
        assert_eq!(boxed.embed_one("rust").unwrap().len(), 64);
        assert_eq!(boxed.embed(&["rust", "async"]).unwrap().len(), 2);
        assert!(boxed.embed_sparse(&[]).is_some());
        let sparse = boxed.embed_sparse(&["rust"]).unwrap().unwrap();
        assert_eq!(sparse[0].to_dense(), boxed.embed_one("rust").unwrap());

        fn takes_provider<P: EmbeddingProvider>(p: P) -> usize {
            p.dimensions()
        }
        assert_eq!(takes_provider(boxed), 64);
    }

    #[test]
    fn a_dense_only_provider_declines_sparse() {
        let stub = crate::embed::StubEmbeddingProvider::new(8).unwrap();
        assert!(stub.embed_sparse(&[]).is_none());
        assert!(stub.embed_sparse(&["rust"]).is_none());
    }

    #[test]
    fn metric_higher_is_better_classification() {
        assert!(SimilarityMetric::Cosine.higher_is_better());
        assert!(SimilarityMetric::DotProduct.higher_is_better());
        assert!(!SimilarityMetric::Euclidean.higher_is_better());
    }

    #[test]
    fn metric_serde_roundtrip() {
        for m in [
            SimilarityMetric::Cosine,
            SimilarityMetric::Euclidean,
            SimilarityMetric::DotProduct,
        ] {
            let s = serde_json::to_string(&m).unwrap();
            let back: SimilarityMetric = serde_json::from_str(&s).unwrap();
            assert_eq!(m, back);
        }
    }

    #[test]
    fn embed_error_is_clone_eq() {
        let e = EmbedError::InputTooLong {
            length: 10000,
            limit: 512,
        };
        assert_eq!(e.clone(), e);
    }
}

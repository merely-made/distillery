use std::collections::{HashMap, HashSet};

use crate::embed::provider::{EmbedError, EmbeddingProvider, SimilarityMetric};
use crate::embed::sparse::SparseVector;

pub const DEFAULT_TOKEN_NGRAM_ORDERS: [usize; 1] = [1];

pub const RECOMMENDED_DIMENSIONS_SHORT_TEXT: std::ops::RangeInclusive<usize> = 256..=512;

#[derive(Debug, Clone, PartialEq)]
pub struct HashingStats {
    pub dimensions: usize,
    pub texts: usize,
    pub features: usize,
    pub distinct_features: usize,
    pub occupied_buckets: usize,
    pub collision_rate: f32,
}

#[derive(Debug, Clone)]
pub struct LexicalEmbeddingProvider {
    dimensions: usize,
    token_ngram_orders: Vec<usize>,
}

impl LexicalEmbeddingProvider {
    pub fn new(dimensions: usize) -> Result<Self, EmbedError> {
        Self::with_token_ngram_orders(dimensions, DEFAULT_TOKEN_NGRAM_ORDERS)
    }

    pub fn with_token_ngram_orders(
        dimensions: usize,
        token_ngram_orders: impl AsRef<[usize]>,
    ) -> Result<Self, EmbedError> {
        if dimensions == 0 {
            return Err(EmbedError::InvalidConfig(
                "dimensions must be > 0".to_string(),
            ));
        }
        let mut token_ngram_orders = token_ngram_orders.as_ref().to_vec();
        if token_ngram_orders.is_empty() {
            return Err(EmbedError::InvalidConfig(
                "token n-gram orders must not be empty".to_string(),
            ));
        }
        if token_ngram_orders.contains(&0) {
            return Err(EmbedError::InvalidConfig(
                "token n-gram orders must be > 0".to_string(),
            ));
        }
        token_ngram_orders.sort_unstable();
        token_ngram_orders.dedup();
        Ok(Self {
            dimensions,
            token_ngram_orders,
        })
    }

    pub fn token_ngram_orders(&self) -> &[usize] {
        &self.token_ngram_orders
    }

    fn hashed_pairs(&self, text: &str) -> Vec<(u32, f32)> {
        let tokens: Vec<String> = tokenize(text).collect();
        let mut pairs: Vec<(u32, f32)> = Vec::new();
        for &order in &self.token_ngram_orders {
            for ngram in tokens.windows(order) {
                let h = hash_token_ngram(ngram);
                let idx = (h % self.dimensions as u64) as u32;
                let sign = if (h >> 63) & 1 == 0 { 1.0 } else { -1.0 };
                pairs.push((idx, sign));
            }
        }
        pairs.sort_by_key(|&(idx, _)| idx);
        let mut merged: Vec<(u32, f32)> = Vec::with_capacity(pairs.len());
        for (idx, weight) in pairs {
            match merged.last_mut() {
                Some(last) if last.0 == idx => last.1 += weight,
                _ => merged.push((idx, weight)),
            }
        }
        merged.retain(|&(_, weight)| weight != 0.0);
        merged
    }

    fn embed_text(&self, text: &str) -> Vec<f32> {
        let mut vec = vec![0.0f32; self.dimensions];
        for (idx, weight) in self.hashed_pairs(text) {
            vec[idx as usize] = weight;
        }
        l2_normalize(&mut vec);
        vec
    }

    pub fn embed_sparse_one(&self, text: &str) -> SparseVector {
        let mut sparse = SparseVector::from_sorted(self.dimensions, self.hashed_pairs(text));
        sparse.l2_normalize();
        sparse
    }

    pub fn hashing_stats<'a, I: IntoIterator<Item = &'a str>>(&self, texts: I) -> HashingStats {
        let mut distinct: HashMap<String, u32> = HashMap::new();
        let mut features = 0usize;
        let mut texts_seen = 0usize;
        for text in texts {
            texts_seen += 1;
            let tokens: Vec<String> = tokenize(text).collect();
            for &order in &self.token_ngram_orders {
                for ngram in tokens.windows(order) {
                    features += 1;
                    let name = ngram.join("\u{1f}");
                    distinct.entry(name).or_insert_with(|| {
                        (hash_token_ngram(ngram) % self.dimensions as u64) as u32
                    });
                }
            }
        }
        let occupied: HashSet<u32> = distinct.values().copied().collect();
        let distinct_features = distinct.len();
        let occupied_buckets = occupied.len();
        let collision_rate = if distinct_features == 0 {
            0.0
        } else {
            (distinct_features - occupied_buckets) as f32 / distinct_features as f32
        };
        HashingStats {
            dimensions: self.dimensions,
            texts: texts_seen,
            features,
            distinct_features,
            occupied_buckets,
            collision_rate,
        }
    }
}

impl EmbeddingProvider for LexicalEmbeddingProvider {
    #[cfg(feature = "persistence")]
    fn compatibility_space(&self) -> Option<eidetic::models::embedding::EmbeddingSpaceV1> {
        use eidetic::models::embedding::*;
        let component = |name: &str| EmbeddingComponentV1 {
            name: name.into(),
            revision: "v1".into(),
            parameters: Default::default(),
            artifacts: Default::default(),
        };
        let mut producer = component("esp.signed-fnv1a64-token-ngram");
        producer.parameters.insert(
            "orders".into(),
            self.token_ngram_orders
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
        let mut tokenizer = component("rust.unicode-alphanumeric-lowercase");
        tokenizer.parameters.insert(
            "unicode".into(),
            format!("{:?}", std::char::UNICODE_VERSION),
        );
        Some(EmbeddingSpaceV1 {
            producer,
            tokenizer,
            preprocessing: component("identity"),
            pooling: "signed-feature-sum".into(),
            query_prefix: "".into(),
            document_prefix: "".into(),
            normalization: "l2-f32".into(),
            dimensions: self.dimensions,
            metric: EmbeddingMetric::Cosine,
        })
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn metric(&self) -> SimilarityMetric {
        SimilarityMetric::Cosine
    }

    fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, EmbedError> {
        Ok(texts.iter().map(|t| self.embed_text(t)).collect())
    }

    fn embed_sparse(&self, texts: &[&str]) -> Option<Result<Vec<SparseVector>, EmbedError>> {
        Some(Ok(texts.iter().map(|t| self.embed_sparse_one(t)).collect()))
    }
}

fn tokenize(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_lowercase())
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a_64(text: &str) -> u64 {
    let mut h = FNV_OFFSET;
    for byte in text.bytes() {
        h ^= byte as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

fn hash_token_ngram(tokens: &[String]) -> u64 {
    if let [token] = tokens {
        return fnv1a_64(token);
    }

    let mut h = FNV_OFFSET;
    for (position, token) in tokens.iter().enumerate() {
        if position > 0 {
            h ^= 0x1f;
            h = h.wrapping_mul(FNV_PRIME);
        }
        for byte in token.bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    h
}

fn l2_normalize(vec: &mut [f32]) {
    let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for x in vec.iter_mut() {
            *x /= norm;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn dimensions_and_orders_must_be_valid() {
        assert!(LexicalEmbeddingProvider::new(0).is_err());
        assert!(LexicalEmbeddingProvider::new(256).is_ok());
        assert!(LexicalEmbeddingProvider::with_token_ngram_orders(256, []).is_err());
        assert!(LexicalEmbeddingProvider::with_token_ngram_orders(256, [0, 1]).is_err());
    }

    #[test]
    fn unigram_is_the_canonical_compatibility_default() {
        let default = LexicalEmbeddingProvider::new(64).unwrap();
        let explicit = LexicalEmbeddingProvider::with_token_ngram_orders(64, [1]).unwrap();
        assert_eq!(default.token_ngram_orders(), DEFAULT_TOKEN_NGRAM_ORDERS);
        assert_eq!(
            default.embed_one("Rust, async runtime!").unwrap(),
            explicit.embed_one("Rust, async runtime!").unwrap()
        );

        let vector = default.embed_one("Rust, async runtime!").unwrap();
        let expected = 1.0f32 / 3.0f32.sqrt();
        assert!((vector[39] + expected).abs() < 1.0e-6);
        assert!((vector[43] - expected).abs() < 1.0e-6);
        assert!((vector[47] - expected).abs() < 1.0e-6);
        assert_eq!(vector.iter().filter(|&&value| value != 0.0).count(), 3);
    }

    #[test]
    fn token_ngram_orders_are_canonicalized() {
        let provider = LexicalEmbeddingProvider::with_token_ngram_orders(64, [3, 1, 2, 2]).unwrap();
        assert_eq!(provider.token_ngram_orders(), [1, 2, 3]);
    }

    #[test]
    fn higher_orders_distinguish_phrase_order() {
        let unigram = LexicalEmbeddingProvider::new(4096).unwrap();
        let bigram = LexicalEmbeddingProvider::with_token_ngram_orders(4096, [1, 2]).unwrap();
        let phrase = "open downloads folder";
        let reordered = "folder downloads open";

        assert_eq!(
            unigram.embed_one(phrase).unwrap(),
            unigram.embed_one(reordered).unwrap()
        );
        let phrase_vector = bigram.embed_one(phrase).unwrap();
        let reordered_vector = bigram.embed_one(reordered).unwrap();
        assert!(cosine(&phrase_vector, &reordered_vector) < 0.75);
    }

    #[test]
    fn metric_is_cosine_and_output_is_normalized() {
        let p = LexicalEmbeddingProvider::new(256).unwrap();
        assert_eq!(p.metric(), SimilarityMetric::Cosine);
        let v = p.embed_one("the quick brown fox").unwrap();
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");
    }

    #[test]
    fn deterministic_same_input() {
        let p = LexicalEmbeddingProvider::new(128).unwrap();
        assert_eq!(
            p.embed_one("rust async runtime").unwrap(),
            p.embed_one("rust async runtime").unwrap()
        );
    }

    #[test]
    fn shared_tokens_are_more_similar_than_disjoint_ones() {
        let p = LexicalEmbeddingProvider::new(512).unwrap();
        let a = p.embed_one("async rust programming").unwrap();
        let related = p.embed_one("rust runtime internals").unwrap();
        let unrelated = p.embed_one("italian dinner recipes").unwrap();
        let sim_related = cosine(&a, &related);
        let sim_unrelated = cosine(&a, &unrelated);
        assert!(
            sim_related > sim_unrelated,
            "shared-token pair ({sim_related}) should out-score the disjoint pair ({sim_unrelated})"
        );
    }

    #[test]
    fn case_and_punctuation_are_folded() {
        let p = LexicalEmbeddingProvider::new(256).unwrap();
        let a = p.embed_one("Rust, Async!").unwrap();
        let b = p.embed_one("rust async").unwrap();
        assert!(
            cosine(&a, &b) > 0.999,
            "case/punct should fold to the same tokens"
        );
    }

    #[test]
    fn empty_and_tokenless_text_is_the_zero_vector() {
        let p = LexicalEmbeddingProvider::new(64).unwrap();
        for text in ["", "   ", "!!! ---"] {
            let v = p.embed_one(text).unwrap();
            assert_eq!(v.len(), 64);
            assert!(
                v.iter().all(|&x| x == 0.0),
                "tokenless {text:?} → zero vector"
            );
        }
    }

    #[test]
    fn batch_preserves_order() {
        let p = LexicalEmbeddingProvider::new(64).unwrap();
        let texts = ["alpha beta", "gamma", "delta epsilon zeta"];
        let batch = p.embed(&texts).unwrap();
        for (i, t) in texts.iter().enumerate() {
            assert_eq!(batch[i], p.embed_one(t).unwrap(), "mismatch at {i}");
        }
    }
}

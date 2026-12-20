use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::Hash;

use serde::{Deserialize, Serialize};

use crate::embed::provider::SimilarityMetric;

#[derive(Debug, Clone, PartialEq)]
pub enum IndexError {
    DimensionMismatch { expected: usize, got: usize },
    EmptyInput,
}

pub trait IndexVector {
    type Query: ?Sized;

    fn dimensions(&self) -> usize;

    fn query_dimensions(query: &Self::Query) -> usize;

    fn score(metric: SimilarityMetric, query: &Self::Query, stored: &Self) -> f32;
}

impl IndexVector for Vec<f32> {
    type Query = [f32];

    fn dimensions(&self) -> usize {
        self.len()
    }

    fn query_dimensions(query: &[f32]) -> usize {
        query.len()
    }

    fn score(metric: SimilarityMetric, query: &[f32], stored: &Self) -> f32 {
        score(metric, query, stored)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorIndex<K: Hash + Eq + Clone, V = Vec<f32>> {
    dimensions: usize,
    metric: SimilarityMetric,
    entries: HashMap<K, V>,
}

impl<K: Hash + Eq + Clone, V> VectorIndex<K, V> {
    pub fn new(dimensions: usize, metric: SimilarityMetric) -> Self {
        Self {
            dimensions,
            metric,
            entries: HashMap::new(),
        }
    }

    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    pub fn metric(&self) -> SimilarityMetric {
        self.metric
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn remove(&mut self, key: &K) -> Option<V> {
        self.entries.remove(key)
    }

    pub fn get(&self, key: &K) -> Option<&V> {
        self.entries.get(key)
    }

    pub fn contains(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

impl<K: Hash + Eq + Clone, V: IndexVector> VectorIndex<K, V> {
    pub fn insert(&mut self, key: K, vector: V) -> Result<(), IndexError> {
        if vector.dimensions() != self.dimensions {
            return Err(IndexError::DimensionMismatch {
                expected: self.dimensions,
                got: vector.dimensions(),
            });
        }
        self.entries.insert(key, vector);
        Ok(())
    }

    pub fn nearest(&self, query: &V::Query, k: usize) -> Result<Vec<(K, f32)>, IndexError>
    where
        K: Ord,
    {
        let got = V::query_dimensions(query);
        if got != self.dimensions {
            return Err(IndexError::DimensionMismatch {
                expected: self.dimensions,
                got,
            });
        }
        if k == 0 {
            return Err(IndexError::EmptyInput);
        }
        let mut scored: Vec<(K, f32)> = self
            .entries
            .iter()
            .map(|(key, vec)| (key.clone(), V::score(self.metric, query, vec)))
            .collect();
        select_top(&mut scored, k, self.metric);
        Ok(scored)
    }
}

pub(crate) fn score(metric: SimilarityMetric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        SimilarityMetric::Cosine => cosine_similarity(a, b),
        SimilarityMetric::DotProduct => dot(a, b),
        SimilarityMetric::Euclidean => euclidean(a, b),
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na <= f32::EPSILON || nb <= f32::EPSILON {
        return 0.0;
    }
    dot(a, b) / (na * nb)
}

fn euclidean(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

pub(crate) fn rank_order<K: Ord>(
    metric: SimilarityMetric,
    a: &(K, f32),
    b: &(K, f32),
) -> Ordering {
    let by_score = if metric.higher_is_better() {
        b.1.partial_cmp(&a.1)
    } else {
        a.1.partial_cmp(&b.1)
    };
    by_score
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.0.cmp(&b.0))
}

pub(crate) fn select_top<K: Ord>(scored: &mut Vec<(K, f32)>, k: usize, metric: SimilarityMetric) {
    if k < scored.len() {
        scored.select_nth_unstable_by(k, |a, b| rank_order(metric, a, b));
        scored.truncate(k);
    }
    scored.sort_unstable_by(|a, b| rank_order(metric, a, b));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_index() -> VectorIndex<u32> {
        VectorIndex::new(3, SimilarityMetric::Cosine)
    }

    #[test]
    fn new_index_is_empty() {
        let idx = cosine_index();
        assert!(idx.is_empty());
        assert_eq!(idx.len(), 0);
        assert_eq!(idx.dimensions(), 3);
        assert_eq!(idx.metric(), SimilarityMetric::Cosine);
    }

    #[test]
    fn insert_and_get_roundtrip() {
        let mut idx = cosine_index();
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        let v = idx.get(&1).unwrap();
        assert_eq!(*v, vec![1.0, 0.0, 0.0]);
    }

    #[test]
    fn insert_dimension_mismatch_errors() {
        let mut idx = cosine_index();
        let err = idx.insert(1, vec![1.0, 0.0]).unwrap_err();
        assert_eq!(
            err,
            IndexError::DimensionMismatch {
                expected: 3,
                got: 2
            }
        );
    }

    #[test]
    fn insert_overwrites_existing_key() {
        let mut idx = cosine_index();
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        idx.insert(1, vec![0.0, 1.0, 0.0]).unwrap();
        assert_eq!(idx.len(), 1);
        assert_eq!(*idx.get(&1).unwrap(), vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn remove_returns_prior_value() {
        let mut idx = cosine_index();
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        let removed = idx.remove(&1);
        assert_eq!(removed, Some(vec![1.0, 0.0, 0.0]));
        assert!(idx.is_empty());
    }

    #[test]
    fn remove_missing_returns_none() {
        let mut idx = cosine_index();
        assert!(idx.remove(&42).is_none());
    }

    #[test]
    fn contains_reflects_state() {
        let mut idx = cosine_index();
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        assert!(idx.contains(&1));
        assert!(!idx.contains(&2));
    }

    #[test]
    fn nearest_cosine_returns_aligned_first() {
        let mut idx = cosine_index();
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        idx.insert(2, vec![0.0, 1.0, 0.0]).unwrap();
        idx.insert(3, vec![0.0, 0.0, 1.0]).unwrap();
        let result = idx.nearest(&[1.0, 0.0, 0.0], 3).unwrap();
        assert_eq!(result[0].0, 1);
        assert!((result[0].1 - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn nearest_truncates_to_k() {
        let mut idx = cosine_index();
        for i in 0..10 {
            let mut v = vec![0.0; 3];
            v[i % 3] = 1.0;
            idx.insert(i as u32, v).unwrap();
        }
        let result = idx.nearest(&[1.0, 0.0, 0.0], 3).unwrap();
        assert_eq!(result.len(), 3);
    }

    #[test]
    fn nearest_dimension_mismatch_errors() {
        let mut idx = cosine_index();
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        let err = idx.nearest(&[1.0, 0.0], 1).unwrap_err();
        assert_eq!(
            err,
            IndexError::DimensionMismatch {
                expected: 3,
                got: 2
            }
        );
    }

    #[test]
    fn nearest_with_k_zero_errors() {
        let mut idx = cosine_index();
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        let err = idx.nearest(&[1.0, 0.0, 0.0], 0).unwrap_err();
        assert_eq!(err, IndexError::EmptyInput);
    }

    #[test]
    fn nearest_on_empty_index_returns_empty_vec() {
        let idx = cosine_index();
        let result = idx.nearest(&[1.0, 0.0, 0.0], 5).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn euclidean_metric_lower_is_better() {
        let mut idx = VectorIndex::<u32>::new(2, SimilarityMetric::Euclidean);
        idx.insert(1, vec![0.0, 0.0]).unwrap();
        idx.insert(2, vec![10.0, 10.0]).unwrap();
        let result = idx.nearest(&[0.0, 0.1], 2).unwrap();
        assert_eq!(result[0].0, 1);
        assert_eq!(result[1].0, 2);
        assert!(result[0].1 < result[1].1);
    }

    #[test]
    fn dot_product_metric_higher_is_better() {
        let mut idx = VectorIndex::<u32>::new(2, SimilarityMetric::DotProduct);
        idx.insert(1, vec![1.0, 0.0]).unwrap();
        idx.insert(2, vec![0.5, 0.0]).unwrap();
        let result = idx.nearest(&[1.0, 0.0], 2).unwrap();
        assert_eq!(result[0].0, 1);
        assert_eq!(result[1].0, 2);
    }

    #[test]
    fn iter_yields_all_entries() {
        let mut idx = cosine_index();
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        idx.insert(2, vec![0.0, 1.0, 0.0]).unwrap();
        let collected: Vec<_> = idx.iter().map(|(k, _)| *k).collect();
        assert_eq!(collected.len(), 2);
        assert!(collected.contains(&1));
        assert!(collected.contains(&2));
    }

    #[test]
    fn clear_empties_index() {
        let mut idx = cosine_index();
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        idx.clear();
        assert!(idx.is_empty());
    }

    #[test]
    fn ties_order_by_key_regardless_of_insertion_order() {
        let build = |keys: &[u32]| {
            let mut idx = VectorIndex::<u32>::new(2, SimilarityMetric::Cosine);
            for &k in keys {
                idx.insert(k, vec![1.0, 0.0]).unwrap();
            }
            idx.nearest(&[1.0, 0.0], 3).unwrap()
        };
        let forward = build(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let backward = build(&[8, 7, 6, 5, 4, 3, 2, 1]);
        assert_eq!(forward, backward);
        assert_eq!(
            forward.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn euclidean_ties_also_order_by_key() {
        let mut idx = VectorIndex::<u32>::new(2, SimilarityMetric::Euclidean);
        for k in [5u32, 1, 3] {
            idx.insert(k, vec![0.0, 1.0]).unwrap();
        }
        let hits = idx.nearest(&[0.0, 0.0], 2).unwrap();
        assert_eq!(hits.iter().map(|(k, _)| *k).collect::<Vec<_>>(), vec![1, 3]);
    }

    #[test]
    fn cosine_zero_vector_query_returns_zero_scores() {
        let mut idx = cosine_index();
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        let result = idx.nearest(&[0.0, 0.0, 0.0], 1).unwrap();
        assert_eq!(result[0].1, 0.0);
    }
}

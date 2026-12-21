use serde::{Deserialize, Serialize};

use crate::embed::index::{IndexError, IndexVector, VectorIndex};
use crate::embed::provider::SimilarityMetric;

pub type SparseIndex<K> = VectorIndex<K, SparseVector>;

const ENTRY_BYTES: usize = std::mem::size_of::<(u32, f32)>();

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseVector {
    dimensions: usize,
    entries: Vec<(u32, f32)>,
}

impl SparseVector {
    pub fn from_pairs(dimensions: usize, mut pairs: Vec<(u32, f32)>) -> Result<Self, IndexError> {
        if pairs.iter().any(|&(i, _)| i as usize >= dimensions) {
            return Err(IndexError::DimensionMismatch {
                expected: dimensions,
                got: pairs
                    .iter()
                    .map(|&(i, _)| i as usize + 1)
                    .max()
                    .unwrap_or(0),
            });
        }
        pairs.sort_by_key(|&(i, _)| i);
        coalesce(&mut pairs);
        pairs.retain(|&(_, w)| w != 0.0);
        Ok(Self {
            dimensions,
            entries: pairs,
        })
    }

    pub(crate) fn from_sorted(dimensions: usize, entries: Vec<(u32, f32)>) -> Self {
        Self {
            dimensions,
            entries,
        }
    }

    pub fn from_dense(dense: &[f32]) -> Self {
        Self {
            dimensions: dense.len(),
            entries: dense
                .iter()
                .enumerate()
                .filter(|&(_, &w)| w != 0.0)
                .map(|(i, &w)| (i as u32, w))
                .collect(),
        }
    }

    pub fn dimensions(&self) -> usize {
        self.dimensions
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[(u32, f32)] {
        &self.entries
    }

    pub fn heap_bytes(&self) -> usize {
        self.entries.capacity() * ENTRY_BYTES
    }

    pub fn to_dense(&self) -> Vec<f32> {
        let mut dense = vec![0.0f32; self.dimensions];
        for &(i, w) in &self.entries {
            dense[i as usize] = w;
        }
        dense
    }

    pub fn norm(&self) -> f32 {
        self.entries.iter().map(|&(_, w)| w * w).sum::<f32>().sqrt()
    }

    pub fn l2_normalize(&mut self) {
        let norm = self.norm();
        if norm > f32::EPSILON {
            for (_, w) in self.entries.iter_mut() {
                *w /= norm;
            }
        }
    }

    pub fn dot(&self, other: &Self) -> f32 {
        let (mut i, mut j) = (0usize, 0usize);
        let mut acc = 0.0f32;
        while i < self.entries.len() && j < other.entries.len() {
            let (ai, aw) = self.entries[i];
            let (bi, bw) = other.entries[j];
            match ai.cmp(&bi) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    acc += aw * bw;
                    i += 1;
                    j += 1;
                },
            }
        }
        acc
    }

    pub fn cosine(&self, other: &Self) -> f32 {
        let (na, nb) = (self.norm(), other.norm());
        if na <= f32::EPSILON || nb <= f32::EPSILON {
            return 0.0;
        }
        self.dot(other) / (na * nb)
    }

    pub fn euclidean(&self, other: &Self) -> f32 {
        let (mut i, mut j) = (0usize, 0usize);
        let mut acc = 0.0f32;
        while i < self.entries.len() || j < other.entries.len() {
            let a = self.entries.get(i).copied();
            let b = other.entries.get(j).copied();
            match (a, b) {
                (Some((ai, aw)), Some((bi, bw))) if ai == bi => {
                    acc += (aw - bw).powi(2);
                    i += 1;
                    j += 1;
                },
                (Some((ai, aw)), Some((bi, _))) if ai < bi => {
                    acc += aw.powi(2);
                    i += 1;
                },
                (Some(_), Some((_, bw))) => {
                    acc += bw.powi(2);
                    j += 1;
                },
                (Some((_, aw)), None) => {
                    acc += aw.powi(2);
                    i += 1;
                },
                (None, Some((_, bw))) => {
                    acc += bw.powi(2);
                    j += 1;
                },
                (None, None) => break,
            }
        }
        acc.sqrt()
    }
}

impl IndexVector for SparseVector {
    type Query = SparseVector;

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn query_dimensions(query: &Self) -> usize {
        query.dimensions
    }

    fn score(metric: SimilarityMetric, query: &Self, stored: &Self) -> f32 {
        match metric {
            SimilarityMetric::Cosine => query.cosine(stored),
            SimilarityMetric::DotProduct => query.dot(stored),
            SimilarityMetric::Euclidean => query.euclidean(stored),
        }
    }
}

fn coalesce(pairs: &mut Vec<(u32, f32)>) {
    let mut write = 0usize;
    let mut read = 0usize;
    while read < pairs.len() {
        let index = pairs[read].0;
        let mut weight = 0.0f32;
        while read < pairs.len() && pairs[read].0 == index {
            weight += pairs[read].1;
            read += 1;
        }
        pairs[write] = (index, weight);
        write += 1;
    }
    pairs.truncate(write);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense(v: &[f32]) -> Vec<f32> {
        v.to_vec()
    }

    #[test]
    fn from_pairs_sorts_coalesces_and_range_checks() {
        let v = SparseVector::from_pairs(8, vec![(5, 1.0), (1, 2.0), (5, -0.5)]).unwrap();
        assert_eq!(v.entries(), [(1, 2.0), (5, 0.5)]);
        let cancelled = SparseVector::from_pairs(8, vec![(3, 1.0), (3, -1.0), (6, 1.0)]).unwrap();
        assert_eq!(cancelled.entries(), [(6, 1.0)]);
        assert!(SparseVector::from_pairs(4, vec![(4, 1.0)]).is_err());
    }

    #[test]
    fn dense_roundtrip_preserves_every_bit() {
        let d = dense(&[0.0, -0.25, 0.0, 0.5, 0.0, 0.0, 0.125, 0.0]);
        let s = SparseVector::from_dense(&d);
        assert_eq!(s.len(), 3);
        assert_eq!(s.to_dense(), d);
    }

    #[test]
    fn normalize_matches_the_dense_normalizer() {
        let d = dense(&[0.0, 1.0, 0.0, -1.0, 1.0]);
        let mut s = SparseVector::from_dense(&d);
        s.l2_normalize();
        let expected = 1.0f32 / 3.0f32.sqrt();
        assert_eq!(s.to_dense(), vec![0.0, expected, 0.0, -expected, expected]);
    }

    #[test]
    fn zero_vector_normalizes_to_itself() {
        let mut s = SparseVector::from_dense(&[0.0, 0.0, 0.0]);
        s.l2_normalize();
        assert!(s.is_empty());
        assert_eq!(s.norm(), 0.0);
    }

    #[test]
    fn dot_cosine_and_euclidean_match_the_dense_arithmetic() {
        let a = dense(&[0.0, 0.6, 0.0, 0.8, 0.0]);
        let b = dense(&[0.5, 0.5, 0.0, 0.5, 0.5]);
        let (sa, sb) = (SparseVector::from_dense(&a), SparseVector::from_dense(&b));

        let dense_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert_eq!(sa.dot(&sb), dense_dot);

        let dense_dist: f32 = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt();
        assert_eq!(sa.euclidean(&sb), dense_dist);

        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert_eq!(sa.cosine(&sb), dense_dot / (na * nb));
    }

    #[test]
    fn degenerate_cosine_is_zero() {
        let a = SparseVector::from_dense(&[1.0, 0.0]);
        let z = SparseVector::from_dense(&[0.0, 0.0]);
        assert_eq!(a.cosine(&z), 0.0);
        assert_eq!(z.cosine(&a), 0.0);
    }

    #[test]
    fn index_over_sparse_shares_the_nearest_surface() {
        let mut idx = SparseIndex::<u32>::new(4, SimilarityMetric::Cosine);
        idx.insert(1, SparseVector::from_dense(&[1.0, 0.0, 0.0, 0.0]))
            .unwrap();
        idx.insert(2, SparseVector::from_dense(&[0.0, 1.0, 0.0, 0.0]))
            .unwrap();
        let query = SparseVector::from_dense(&[1.0, 0.0, 0.0, 0.0]);
        let hits = idx.nearest(&query, 2).unwrap();
        assert_eq!(hits[0].0, 1);
        assert_eq!(hits[0].1, 1.0);

        let wrong = SparseVector::from_dense(&[1.0, 0.0]);
        assert!(matches!(
            idx.nearest(&wrong, 1),
            Err(IndexError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            idx.insert(3, SparseVector::from_dense(&[1.0])),
            Err(IndexError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            idx.nearest(&query, 0),
            Err(IndexError::EmptyInput)
        ));
    }

    #[test]
    fn heap_bytes_is_eight_per_entry() {
        let v = SparseVector::from_pairs(4096, vec![(3, 1.0), (900, 1.0)]).unwrap();
        assert_eq!(v.heap_bytes(), 2 * ENTRY_BYTES);
        assert_eq!(ENTRY_BYTES, 8);
    }

    #[test]
    fn serde_roundtrip() {
        let v = SparseVector::from_pairs(64, vec![(1, 0.5), (9, -0.5)]).unwrap();
        let back: SparseVector = serde_json::from_str(&serde_json::to_string(&v).unwrap()).unwrap();
        assert_eq!(v, back);
    }
}

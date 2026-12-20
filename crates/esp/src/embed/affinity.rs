use std::borrow::Borrow;
use std::collections::HashSet;
use std::hash::Hash;

use crate::embed::index::{IndexError, IndexVector, VectorIndex};

pub fn affinity_pairs<K, V>(
    index: &VectorIndex<K, V>,
    top_k: usize,
    min_similarity: f32,
) -> Result<Vec<(K, K, f32)>, IndexError>
where
    K: Hash + Eq + Clone + Ord,
    V: IndexVector + Clone + Borrow<V::Query>,
{
    let mut scan = AffinityScan::new(index, top_k, min_similarity);
    while !scan.advance(index, usize::MAX)? {}
    Ok(scan.into_pairs())
}

#[derive(Clone, Debug)]
pub struct AffinityScan<K, V> {
    entries: Vec<(K, V)>,
    next: usize,
    top_k: usize,
    min_similarity: f32,
    seen: HashSet<(K, K)>,
    pairs: Vec<(K, K, f32)>,
}

impl<K, V> AffinityScan<K, V>
where
    K: Hash + Eq + Clone + Ord,
    V: IndexVector + Clone + Borrow<V::Query>,
{
    pub fn new(index: &VectorIndex<K, V>, top_k: usize, min_similarity: f32) -> Self {
        let mut entries: Vec<(K, V)> = index
            .iter()
            .map(|(key, vector)| (key.clone(), vector.clone()))
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        Self {
            entries,
            next: 0,
            top_k,
            min_similarity,
            seen: HashSet::new(),
            pairs: Vec::new(),
        }
    }

    pub fn advance(&mut self, index: &VectorIndex<K, V>, rows: usize) -> Result<bool, IndexError> {
        let end = self.next.saturating_add(rows).min(self.entries.len());
        while self.next < end {
            let (key, vector) = &self.entries[self.next];
            let neighbours = index.nearest(vector.borrow(), self.top_k + 1)?;
            for (neighbour, similarity) in neighbours {
                if &neighbour == key || similarity < self.min_similarity {
                    continue;
                }
                if self.seen.contains(&(neighbour.clone(), key.clone())) {
                    continue;
                }
                if self.seen.insert((key.clone(), neighbour.clone())) {
                    self.pairs
                        .push((key.clone(), neighbour, similarity.clamp(0.0, 1.0)));
                }
            }
            self.next += 1;
        }
        Ok(self.next >= self.entries.len())
    }

    pub fn progress(&self) -> (usize, usize) {
        (self.next, self.entries.len())
    }

    pub fn into_pairs(self) -> Vec<(K, K, f32)> {
        self.pairs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::provider::SimilarityMetric;

    fn two_cluster_index() -> VectorIndex<u32> {
        let mut index = VectorIndex::new(4, SimilarityMetric::Cosine);
        index.insert(1, vec![1.0, 0.0, 0.0, 0.0]).unwrap();
        index.insert(2, vec![0.95, 0.05, 0.0, 0.0]).unwrap();
        index.insert(3, vec![0.9, 0.1, 0.0, 0.0]).unwrap();
        index.insert(4, vec![0.0, 1.0, 0.0, 0.0]).unwrap();
        index.insert(5, vec![0.05, 0.95, 0.0, 0.0]).unwrap();
        index.insert(6, vec![0.1, 0.9, 0.0, 0.0]).unwrap();
        index
    }

    fn has_pair(pairs: &[(u32, u32, f32)], a: u32, b: u32) -> bool {
        pairs
            .iter()
            .any(|&(x, y, _)| (x == a && y == b) || (x == b && y == a))
    }

    #[test]
    fn pairs_connect_within_clusters_not_across() {
        let index = two_cluster_index();
        let pairs = affinity_pairs(&index, 3, 0.8).unwrap();
        for &(a, b) in &[(1, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 6)] {
            assert!(has_pair(&pairs, a, b), "missing intra-cluster pair {a},{b}");
        }
        for a in [1, 2, 3] {
            for b in [4, 5, 6] {
                assert!(
                    !has_pair(&pairs, a, b),
                    "cross-cluster pair {a},{b} should be below threshold"
                );
            }
        }
    }

    #[test]
    fn symmetric_pairs_are_deduped() {
        let index = two_cluster_index();
        let pairs = affinity_pairs(&index, 5, 0.8).unwrap();
        let mut seen = HashSet::new();
        for &(a, b, _) in &pairs {
            let canon = if a < b { (a, b) } else { (b, a) };
            assert!(seen.insert(canon), "duplicate pair {a},{b}");
        }
    }

    #[test]
    fn weights_are_clamped_and_similarity_ordered() {
        let index = two_cluster_index();
        let pairs = affinity_pairs(&index, 3, 0.8).unwrap();
        for &(_, _, w) in &pairs {
            assert!((0.0..=1.0).contains(&w), "weight out of range: {w}");
        }
        let w = |a: u32, b: u32| {
            pairs
                .iter()
                .find(|&&(x, y, _)| (x == a && y == b) || (x == b && y == a))
                .map(|&(_, _, w)| w)
                .unwrap()
        };
        assert!(
            w(1, 2) >= w(1, 3),
            "closer pair should weigh at least as much"
        );
    }

    #[test]
    fn empty_index_yields_no_pairs() {
        let index = VectorIndex::<u32>::new(4, SimilarityMetric::Cosine);
        assert!(affinity_pairs(&index, 3, 0.8).unwrap().is_empty());
    }

    #[test]
    fn sparse_and_stepped_searches_match_the_dense_one() {
        use crate::embed::{EmbeddingProvider, LexicalEmbeddingProvider, SparseIndex};
        let provider = LexicalEmbeddingProvider::new(256).unwrap();
        let texts = [
            "rust async runtime",
            "async rust internals",
            "sourdough bread starter",
            "baking bread at home",
            "saturn rings",
            "the rings of saturn",
        ];
        let mut dense = VectorIndex::new(256, SimilarityMetric::Cosine);
        let mut sparse = SparseIndex::new(256, SimilarityMetric::Cosine);
        for (i, text) in texts.iter().enumerate() {
            dense
                .insert(i as u32, provider.embed_one(text).unwrap())
                .unwrap();
            sparse
                .insert(i as u32, provider.embed_sparse_one(text))
                .unwrap();
        }
        let whole = affinity_pairs(&dense, 2, 0.1).unwrap();
        assert!(!whole.is_empty(), "the texts pair up");
        assert_eq!(affinity_pairs(&sparse, 2, 0.1).unwrap(), whole);
        let mut scan = AffinityScan::new(&sparse, 2, 0.1);
        let mut steps = 0;
        while !scan.advance(&sparse, 1).unwrap() {
            steps += 1;
        }
        assert_eq!(steps, texts.len() - 1, "one row a step");
        assert_eq!(scan.into_pairs(), whole);
    }
}

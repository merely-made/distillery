use std::collections::HashSet;
use std::hash::Hash;

use burn::tensor::{Device, Tensor, TensorData};

use crate::embed::index::VectorIndex;

pub const AFFINITY_GPU_MIN_ENTRIES: usize = 1024;

pub const SEARCH_GPU_MIN_ENTRIES: usize = 4096;

pub fn cosine_top_k(
    queries: &[Vec<f32>],
    corpus: &[Vec<f32>],
    k: usize,
    device: &Device,
) -> Vec<Vec<(usize, f32)>> {
    let q = queries.len();
    let n = corpus.len();
    if q == 0 {
        return Vec::new();
    }
    if n == 0 || k == 0 {
        return vec![Vec::new(); q];
    }
    let dim = corpus[0].len();
    let k = k.min(n);

    let qn = l2_normalize_rows(rows_to_tensor(queries, dim, device));
    let cn = l2_normalize_rows(rows_to_tensor(corpus, dim, device));
    let sim = qn.matmul(cn.swap_dims(0, 1));
    let scores = sim
        .into_data()
        .try_to_vec::<f32>()
        .expect("similarity readback is f32");

    let mut out = Vec::with_capacity(q);
    for qi in 0..q {
        let row = &scores[qi * n..(qi + 1) * n];
        let mut scored: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        out.push(scored);
    }
    out
}

fn rows_to_tensor(rows: &[Vec<f32>], dim: usize, device: &Device) -> Tensor<2> {
    let mut flat = Vec::with_capacity(rows.len() * dim);
    for row in rows {
        flat.extend_from_slice(row);
    }
    Tensor::from_data(TensorData::new(flat, [rows.len(), dim]), device)
}

fn l2_normalize_rows(t: Tensor<2>) -> Tensor<2> {
    let sq_sum = (t.clone() * t.clone()).sum_dim(1);
    let inv_norm = sq_sum.sqrt().add_scalar(1e-12).recip();
    t * inv_norm
}

pub fn nearest_over_index<K>(
    index: &VectorIndex<K>,
    queries: &[Vec<f32>],
    k: usize,
    device: &Device,
) -> Vec<Vec<(K, f32)>>
where
    K: Hash + Eq + Clone,
{
    let entries: Vec<(K, Vec<f32>)> = index
        .iter()
        .map(|(key, v)| (key.clone(), v.clone()))
        .collect();
    let corpus: Vec<Vec<f32>> = entries.iter().map(|(_, v)| v.clone()).collect();
    cosine_top_k(queries, &corpus, k, device)
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|(pos, score)| (entries[pos].0.clone(), score))
                .collect()
        })
        .collect()
}

pub fn affinity_pairs_over_index<K>(
    index: &VectorIndex<K>,
    top_k: usize,
    min_similarity: f32,
    device: &Device,
) -> Vec<(K, K, f32)>
where
    K: Hash + Eq + Clone,
{
    let entries: Vec<(K, Vec<f32>)> = index
        .iter()
        .map(|(key, v)| (key.clone(), v.clone()))
        .collect();
    if entries.len() < 2 {
        return Vec::new();
    }
    let vectors: Vec<Vec<f32>> = entries.iter().map(|(_, v)| v.clone()).collect();
    let neighbours = cosine_top_k(&vectors, &vectors, top_k + 1, device);

    let mut seen: HashSet<(K, K)> = HashSet::new();
    let mut pairs: Vec<(K, K, f32)> = Vec::new();
    for (i, (key, _)) in entries.iter().enumerate() {
        for &(pos, similarity) in &neighbours[i] {
            let neighbour = &entries[pos].0;
            if neighbour == key || similarity < min_similarity {
                continue;
            }
            if seen.contains(&(neighbour.clone(), key.clone())) {
                continue;
            }
            if seen.insert((key.clone(), neighbour.clone())) {
                pairs.push((key.clone(), neighbour.clone(), similarity.clamp(0.0, 1.0)));
            }
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::index::VectorIndex;
    use crate::embed::provider::SimilarityMetric;

    fn fixture() -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let corpus = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.9, 0.1, 0.0],
            vec![0.5, 0.5, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        let queries = vec![vec![1.0, 0.0, 0.0]];
        (queries, corpus)
    }

    #[test]
    fn matches_vector_index_nearest() {
        let device = burn::tensor::Device::flex();
        let (queries, corpus) = fixture();
        let k = 3;
        let got = cosine_top_k(&queries, &corpus, k, &device);

        let mut idx = VectorIndex::<usize>::new(3, SimilarityMetric::Cosine);
        for (i, v) in corpus.iter().enumerate() {
            idx.insert(i, v.clone()).unwrap();
        }
        let want = idx.nearest(&queries[0], k).unwrap();

        assert_eq!(got[0].len(), want.len(), "same k");
        for ((gi, gs), (wi, ws)) in got[0].iter().zip(&want) {
            assert_eq!(gi, wi, "same ranked index");
            assert!((gs - ws).abs() < 1e-5, "score {gs} vs reference {ws}");
        }
    }

    #[test]
    fn all_pairs_ranks_self_first() {
        let device = burn::tensor::Device::flex();
        let (_, corpus) = fixture();
        let got = cosine_top_k(&corpus, &corpus, 1, &device);
        for (i, row) in got.iter().enumerate() {
            assert_eq!(row[0].0, i, "item {i} should be its own nearest");
            assert!(
                (row[0].1 - 1.0).abs() < 1e-5,
                "self-cosine ~1, got {}",
                row[0].1
            );
        }
    }

    #[test]
    fn edges_are_handled() {
        let device = burn::tensor::Device::flex();
        let dev = burn::tensor::Device::flex();
        let corpus = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert!(cosine_top_k(&[], &corpus, 2, &dev).is_empty());
        assert_eq!(
            cosine_top_k(&[vec![1.0, 0.0]], &[], 2, &dev),
            vec![Vec::<(usize, f32)>::new()]
        );
        assert_eq!(
            cosine_top_k(&[vec![1.0, 0.0]], &corpus, 0, &dev),
            vec![Vec::<(usize, f32)>::new()]
        );
        assert_eq!(
            cosine_top_k(&[vec![1.0, 0.0]], &corpus, 99, &dev)[0].len(),
            2
        );
    }

    #[test]
    fn zero_query_scores_zero_everywhere() {
        let device = burn::tensor::Device::flex();
        let corpus = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0]];
        let got = cosine_top_k(&[vec![0.0, 0.0, 0.0]], &corpus, 2, &device);
        for (_, s) in &got[0] {
            assert!(s.abs() < 1e-6, "zero query scores ~0, got {s}");
        }
    }

    #[test]
    fn nearest_over_index_matches_cpu_nearest() {
        let device = burn::tensor::Device::flex();
        let mut index = VectorIndex::<u32>::new(3, SimilarityMetric::Cosine);
        index.insert(10, vec![1.0, 0.0, 0.0]).unwrap();
        index.insert(20, vec![0.9, 0.1, 0.0]).unwrap();
        index.insert(30, vec![0.0, 1.0, 0.0]).unwrap();
        let queries = vec![vec![1.0, 0.0, 0.0]];

        let got = nearest_over_index::<u32>(&index, &queries, 2, &device);
        let want = index.nearest(&queries[0], 2).unwrap();
        assert_eq!(got[0].len(), want.len());
        for ((gk, gs), (wk, ws)) in got[0].iter().zip(&want) {
            assert_eq!(gk, wk, "same key ranked");
            assert!((gs - ws).abs() < 1e-5, "score {gs} vs reference {ws}");
        }
    }

    #[test]
    fn affinity_pairs_over_index_matches_cpu() {
        use crate::embed::affinity::affinity_pairs;
        use std::collections::HashMap;
        let device = burn::tensor::Device::flex();
        let mut index = VectorIndex::<u32>::new(4, SimilarityMetric::Cosine);
        for (key, v) in [
            (1u32, vec![1.0, 0.0, 0.0, 0.0]),
            (2, vec![0.95, 0.05, 0.0, 0.0]),
            (3, vec![0.9, 0.1, 0.0, 0.0]),
            (4, vec![0.0, 1.0, 0.0, 0.0]),
            (5, vec![0.05, 0.95, 0.0, 0.0]),
            (6, vec![0.1, 0.9, 0.0, 0.0]),
        ] {
            index.insert(key, v).unwrap();
        }
        let cpu = affinity_pairs(&index, 3, 0.8).unwrap();
        let gpu = affinity_pairs_over_index::<u32>(&index, 3, 0.8, &device);

        let canon = |v: &[(u32, u32, f32)]| -> HashMap<(u32, u32), f32> {
            v.iter()
                .map(|&(a, b, w)| (if a < b { (a, b) } else { (b, a) }, w))
                .collect()
        };
        let (cm, gm) = (canon(&cpu), canon(&gpu));
        assert_eq!(
            cm.len(),
            gm.len(),
            "same pair count: cpu {} gpu {}",
            cm.len(),
            gm.len()
        );
        for (pair, cw) in &cm {
            let gw = gm
                .get(pair)
                .unwrap_or_else(|| panic!("gpu missing pair {pair:?}"));
            assert!((cw - gw).abs() < 1e-5, "weight {cw} vs {gw} for {pair:?}");
        }
    }

    #[cfg(feature = "index-burn-wgpu")]
    #[test]
    fn parity_ndarray_wgpu() {
        let (queries, corpus) = fixture();
        let cpu = cosine_top_k(&queries, &corpus, 4, &Device::flex());
        let gpu = cosine_top_k(
            &queries,
            &corpus,
            4,
            &Device::wgpu(crate::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0),
        );
        assert_eq!(cpu.len(), gpu.len());
        for (rc, rg) in cpu.iter().zip(&gpu) {
            assert_eq!(rc.len(), rg.len());
            for ((ci, cs), (gi, gs)) in rc.iter().zip(rg) {
                assert_eq!(ci, gi, "same ranked index across backends");
                assert!((cs - gs).abs() < 1e-4, "score parity {cs} vs {gs}");
            }
        }
    }

    #[cfg(feature = "index-burn-wgpu")]
    #[test]
    #[ignore = "timing sweep; run in release with --ignored --nocapture (see the doc comment)"]
    fn crossover_cpu_flat_vs_gpu_batched() {
        use std::time::Instant;
        let cpu_device = Device::flex();
        let gpu_device = Device::wgpu(crate::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0);
        let d = 384;
        let k = 10;

        fn corpus(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
            let mut s = seed;
            let mut next = move || {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                (z as f64 / u64::MAX as f64) as f32 * 2.0 - 1.0
            };
            (0..n).map(|_| (0..d).map(|_| next()).collect()).collect()
        }

        let w = corpus(64, d, 1);
        let _ = cosine_top_k(&w, &w, k, &gpu_device);

        let run = |label: &str, corpus_v: &[Vec<f32>], queries: &[Vec<f32>]| {
            let n = corpus_v.len();
            let mut idx = VectorIndex::<usize>::new(d, SimilarityMetric::Cosine);
            for (i, v) in corpus_v.iter().enumerate() {
                idx.insert(i, v.clone()).unwrap();
            }
            let t = Instant::now();
            for q in queries {
                let _ = idx.nearest(q, k).unwrap();
            }
            let cpu = t.elapsed().as_secs_f64() * 1000.0;

            let t = Instant::now();
            let _ = cosine_top_k(queries, corpus_v, k, &gpu_device);
            let gpu = t.elapsed().as_secs_f64() * 1000.0;

            println!(
                "{label},{n},{},{d},{cpu:.2},{gpu:.2},{:.2}x",
                queries.len(),
                cpu / gpu
            );
        };

        println!("shape,N,Q,d,cpu_flat_ms,gpu_batched_ms,speedup");
        for &n in &[256usize, 1024, 4096] {
            let c = corpus(n, d, 7);
            run("all-pairs", &c, &c);
        }
        for &n in &[1024usize, 4096, 16384] {
            let c = corpus(n, d, 9);
            let q: Vec<Vec<f32>> = c.iter().take(8).cloned().collect();
            run("few-query", &c, &q);
        }
    }
}

#![allow(dead_code, clippy::excessive_precision)]

#[derive(Debug, Clone, Copy)]
pub struct Fixture {
    pub text: &'static str,
    pub first_8: [f32; 8],
}

pub const FIXTURES: &[Fixture] = &[
    Fixture {
        text: "This is a sample sentence.",
        first_8: [
            7.7806376e-02,
            7.6462477e-02,
            3.7708830e-02,
            6.0939007e-02,
            4.8807576e-02,
            7.1116691e-03,
            2.0636778e-02,
            2.8646398e-02,
        ],
    },
    Fixture {
        text: "The quick brown fox jumps over the lazy dog.",
        first_8: [
            4.3933518e-02,
            5.8934364e-02,
            4.8178360e-02,
            7.7548020e-02,
            2.6744412e-02,
            -3.7629616e-02,
            -2.6051262e-03,
            -5.9943009e-02,
        ],
    },
    Fixture {
        text: "Embeddings encode meaning into vector space.",
        first_8: [
            -2.6420949e-03,
            -6.0402106e-02,
            1.4868819e-02,
            -8.7817144e-03,
            -3.9719609e-03,
            6.0110290e-02,
            1.2573278e-02,
            -1.8567182e-02,
        ],
    },
];

pub const TOLERANCE: f32 = 1.0e-4;

#[cfg(test)]
fn minilm_dir() -> Option<std::path::PathBuf> {
    std::env::var("ESP_MINILM_DIR")
        .ok()
        .map(std::path::PathBuf::from)
}

#[cfg(test)]
mod fixture_tests {
    use super::*;
    use crate::embed::EmbeddingProvider;
    use crate::embed::bert::loader::{load_artifacts, load_into_model};
    use crate::embed::bert::provider::BertEmbeddingProvider;
    use burn::tensor::Device;

    #[test]
    fn unloaded_provider_returns_model_not_loaded_error() {
        use crate::embed::bert::config::MINILM_L6_V2;
        use crate::embed::provider::EmbedError;
        use burn::tensor::Device;
        let mut cfg = MINILM_L6_V2.clone();
        cfg.hidden_act = "gelu".to_string();
        let p = BertEmbeddingProvider::new(cfg, Device::flex());
        let err = p.embed(&["test"]).unwrap_err();
        assert_eq!(err, EmbedError::ModelNotLoaded);
    }

    #[test]
    #[ignore = "requires ESP_MINILM_DIR pointing at a real all-MiniLM-L6-v2 directory"]
    fn fixture_outputs_match_reference() {
        if FIXTURES.is_empty() {
            return;
        }
        let dir = minilm_dir().expect("ESP_MINILM_DIR must be set");
        let artifacts = load_artifacts(&dir).expect("artifact loading should succeed");

        let device = Device::flex();
        let model = load_into_model(&artifacts, &device).expect("load model");

        let provider = BertEmbeddingProvider::new_with_components(
            artifacts.config.clone(),
            model,
            artifacts.tokenizer,
            device,
        );

        for fixture in FIXTURES {
            let v = provider.embed_one(fixture.text).expect("embed");
            let async_v =
                pollster::block_on(provider.embed_one_async(fixture.text)).expect("async embed");
            assert_eq!(
                v.len(),
                384,
                "fixture {:?}: dimension mismatch",
                fixture.text
            );
            assert_eq!(async_v.len(), v.len());
            for (sync, asynchronous) in v.iter().zip(&async_v) {
                assert!(
                    (sync - asynchronous).abs() < TOLERANCE,
                    "fixture {:?}: sync/async drift: {sync} vs {asynchronous}",
                    fixture.text
                );
            }

            let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(
                (norm - 1.0).abs() < TOLERANCE,
                "fixture {:?}: L2-norm = {norm} (expected ~1.0)",
                fixture.text
            );

            for (i, expected) in fixture.first_8.iter().enumerate() {
                assert!(
                    expected.is_finite(),
                    "fixture {:?}: REFERENCE_FIRST_8[{i}] not yet captured",
                    fixture.text
                );
                let actual = v[i];
                let delta = (actual - expected).abs();
                assert!(
                    delta < TOLERANCE,
                    "fixture {:?} component {i}: expected {expected}, got {actual}, delta {delta}",
                    fixture.text
                );
            }
        }
    }
}

#[cfg(all(test, feature = "bert-validation"))]
mod continuous {

    #[test]
    #[ignore = "continuous validation requires the loader sub-slice + a pinned reference engine"]
    fn corpus_outputs_diverge_within_tolerance() {
        panic!(
            "continuous validation not yet implemented — see bert/validation.rs module docs \
             for the wire-up plan"
        );
    }
}

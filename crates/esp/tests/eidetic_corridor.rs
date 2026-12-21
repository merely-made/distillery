#![cfg(feature = "decoder")]

use std::ops::ControlFlow;

use eidetic::{
    ModelLibrary, ModerationState, NoFetcher, PrivacyClass, ProvenanceOrigin, ProvenanceRecord,
    Timestamp, TrustEnvelope, TrustLevel,
};
use esp::infer::decoder::DecoderProvider;
use esp::infer::{GenerationRequest, InferenceProvider};

use muniment::MemoryBackend as InMemoryStore;

use esp_test_support::decoder as fixture;
use fixture::{CONFIG_JSON, tokenizer_json, weights_bytes};

#[test]
fn decoder_loads_through_eidetic_and_matches_direct_load() {
    let tokenizer = tokenizer_json();
    let weights = weights_bytes();

    let direct = DecoderProvider::from_bytes(
        CONFIG_JSON.as_bytes(),
        tokenizer.as_bytes(),
        &weights,
        "test/tiny-decoder",
        "burn-ndarray",
        &Default::default(),
    )
    .expect("direct from_bytes");
    let request = GenerationRequest {
        prompt: "t1 t5".to_string(),
        max_tokens: 6,
        ..Default::default()
    };
    let reference = direct.generate(&request).expect("direct generate");
    assert!(!reference.is_empty());

    let config_value: serde_json::Value = serde_json::from_str(CONFIG_JSON).unwrap();
    let mut store = InMemoryStore::default();
    let mut fetcher = NoFetcher;
    let manifest_id = pollster::block_on(ModelLibrary::save_model_with_components(
        &mut store,
        "test/tiny-decoder",
        "llama",
        "MIT",
        config_value,
        &weights,
        tokenizer.as_bytes(),
        Vec::new(),
        Vec::new(),
        PrivacyClass::LocalOnly,
        ProvenanceRecord {
            origin: ProvenanceOrigin::Generated,
            upstream: Vec::new(),
            tooling: Some("esp::infer::eidetic_corridor".to_string()),
            generated_at: Timestamp(0),
        },
        TrustEnvelope {
            level: TrustLevel::SelfAsserted,
            signatures: Vec::new(),
            moderation_state: ModerationState::Unreviewed,
        },
        Timestamp(0),
    ))
    .expect("save model");
    let resolved = pollster::block_on(ModelLibrary::resolve_components(
        &mut store,
        &mut fetcher,
        manifest_id,
    ))
    .expect("resolve ok")
    .expect("model present");

    assert_eq!(
        resolved.components.weight_bytes, weights,
        "weights byte-faithful through the store"
    );

    let via_eidetic = DecoderProvider::from_bytes(
        &resolved.components.config_bytes,
        &resolved.components.tokenizer_bytes,
        &resolved.components.weight_bytes,
        &resolved.manifest.model_id,
        "burn-ndarray",
        &Default::default(),
    )
    .expect("from_bytes via eidetic");
    let mut fragments = Vec::new();
    let generated = via_eidetic
        .generate_streaming(&request, &mut |t| {
            fragments.push(t.to_string());
            ControlFlow::Continue(())
        })
        .expect("generate via eidetic");
    assert_eq!(generated, reference, "eidetic corridor must be transparent");
    assert_eq!(fragments.concat(), generated);
}

#![cfg(all(feature = "decision", feature = "inference-gpu"))]

use distillery::decision::{ModelDecider, chat_prompt};
use eidetic::ManifestId;
use esp::infer::decoder::{DecoderDevice, DecoderProvider};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::time::Instant;

const MODEL_ID: &str = "Qwen/Qwen3-0.6B";
const ARTIFACTS: &[(&str, &str)] = &[
    (
        "config.json",
        "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    ),
    (
        "tokenizer.json",
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    ),
    (
        "model.safetensors",
        "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    ),
];

fn artifact(dir: &std::path::Path, name: &str, expected: &str) -> Vec<u8> {
    let bytes = std::fs::read(dir.join(name)).unwrap_or_else(|error| panic!("{name}: {error}"));
    let actual: String = Sha256::digest(&bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(actual, expected, "{name} is not the pinned artifact");
    bytes
}

#[test]
#[ignore = "needs the pinned Qwen3-0.6B checkpoint (ESP_QWEN3_DIR)"]
fn qwen3_makes_one_schema_bound_decision_that_replays() {
    let dir = PathBuf::from(std::env::var_os("ESP_QWEN3_DIR").expect("ESP_QWEN3_DIR"));
    let [config, tokenizer, weights] = [0, 1, 2].map(|at| {
        let (name, digest) = ARTIFACTS[at];
        artifact(&dir, name, digest)
    });
    let (device, placement) = if std::env::var_os("ESP_DECISION_CPU").is_some() {
        (DecoderDevice::flex(), "burn-flex".to_string())
    } else {
        let (device, facts) = distillery::inference::best_gpu_inference_device().unwrap();
        (device, format!("burn-wgpu on {facts}"))
    };
    let loaded = Instant::now();
    let provider =
        DecoderProvider::from_bytes(&config, &tokenizer, &weights, MODEL_ID, &placement, &device)
            .unwrap()
            .with_literal_prompt()
            .with_template_eos("<|im_end|>");
    println!("loaded on {placement} in {:.1?}", loaded.elapsed());

    let operations = json!({
        "type": "object", "additionalProperties": false, "required": ["op", "order"],
        "properties": {
            "op": {"const": "brief"},
            "order": {"type": "array", "minItems": 2, "maxItems": 3,
                      "items": {"type": "integer", "minimum": 0, "maximum": 2}}}});
    let render = chat_prompt(
        &artifact(
            &dir,
            "tokenizer_config.json",
            "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
        ),
        "You choose which passages an evidence brief cites. Reply with one JSON object.".into(),
        "Which passages are about keeping and storing documents? Give their numbers, most \
         relevant first, as {\"op\":\"brief\",\"order\":[...]}."
            .into(),
        json!({"enable_thinking": false}),
    )
    .unwrap();
    let context = "Passage 0: Field notes\nA retained copy remains readable when its origin is offline.\n\n\
         Passage 1: Recipe card\nWhisk two eggs with a pinch of salt.\n\n\
         Passage 2: Local research note\nAcceptance finishes after the destination confirms storage.\n";
    let prompt = render.render(context).unwrap();
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    let manifest =
        serde_json::to_vec(&[ManifestId::of_blob(&config), ManifestId::of_blob(&weights)]).unwrap();
    let decider = ModelDecider::bind(
        provider,
        ManifestId::of_blob(&manifest),
        ManifestId::of_blob(&tokenizer),
        render,
    )
    .unwrap();
    let asked = Instant::now();
    let decision = decider.decide(context, &operations, 32).unwrap();
    println!(
        "decision {} from {} in {:.1?}, {} tokens",
        decision.checkpoint.text,
        decision.provider,
        asked.elapsed(),
        decision.tokens
    );
    assert_eq!(decision.value["op"], "brief");
    let order = decision.value["order"].as_array().unwrap();
    assert!((2..=3).contains(&order.len()));
    assert!(
        order
            .iter()
            .all(|index| index.as_u64().is_some_and(|n| n <= 2))
    );
    assert_eq!(decision.tokens, decision.checkpoint.token_ids.len() as u64);
    assert!(decision.provider.starts_with(MODEL_ID));
    assert!(decision.checkpoint.session.is_some());

    assert_eq!(
        decider.replay(&operations, &decision.checkpoint).unwrap(),
        decision
    );
    let again = decider.decide(context, &operations, 32).unwrap();
    assert_eq!(again.checkpoint.token_ids, decision.checkpoint.token_ids);

    let mut cut = decision.checkpoint.clone();
    cut.token_ids.pop();
    assert!(decider.replay(&operations, &cut).is_err());
    let narrower = json!({"type": "object", "additionalProperties": false, "required": ["op"],
                          "properties": {"op": {"const": "stop"}}});
    assert!(decider.replay(&narrower, &decision.checkpoint).is_err());
    assert!(decider.decide(context, &operations, 3).is_err());
}

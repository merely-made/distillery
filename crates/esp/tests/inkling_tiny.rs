use std::path::PathBuf;

#[cfg(feature = "decoder-wgpu")]
use burn::tensor::{Device, Int, Tensor, TensorData};
use esp::infer::decoder::Body;
use esp::infer::inkling::{Checkpoint, InklingConfig, InklingModel, InklingSettings};

const TOLERANCE: f32 = 1e-4;

fn device() -> Device {
    match std::env::var("ESP_INKLING_DEVICE").as_deref() {
        #[cfg(feature = "decoder-wgpu")]
        Ok("gpu") => Device::wgpu(esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0),
        #[cfg(not(feature = "decoder-wgpu"))]
        Ok("gpu") => panic!("ESP_INKLING_DEVICE=gpu needs feature decoder-wgpu"),
        Ok("cpu") | Err(_) => Device::flex(),
        Ok(other) => panic!("ESP_INKLING_DEVICE is cpu or gpu, not {other}"),
    }
}

fn settings(cache_bytes: usize) -> InklingSettings {
    match std::env::var("ESP_INKLING_DEVICE").as_deref() {
        Ok("gpu") => InklingSettings::gpu(cache_bytes, cache_bytes),
        _ => InklingSettings { expert_cache_bytes: cache_bytes, ..InklingSettings::default() },
    }
}

struct Reference {
    prompt: Vec<i64>,
    continuation: Vec<i64>,
    prompt_scores: Vec<Vec<f32>>,
    continuation_scores: Vec<Vec<f32>>,
}

fn reference() -> Reference {
    let json: serde_json::Value =
        serde_json::from_slice(include_bytes!("fixtures/inkling_tiny/reference.json")).unwrap();
    let ids = |key: &str| serde_json::from_value(json[key].clone()).unwrap();
    let rows = |key: &str| serde_json::from_value(json[key].clone()).unwrap();
    Reference {
        prompt: ids("prompt"),
        continuation: ids("continuation"),
        prompt_scores: rows("prompt_logits"),
        continuation_scores: rows("continuation_logits"),
    }
}

fn model(settings: &InklingSettings) -> InklingModel {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling_tiny");
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    let checkpoint = Checkpoint::open(&directory, &config).unwrap();
    InklingModel::load(checkpoint, settings, &device()).unwrap()
}

fn ids(tokens: &[i64]) -> Tensor<1, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [tokens.len()]), &device())
}

fn rows(scores: Tensor<2>) -> Vec<Vec<f32>> {
    let [_, width] = scores.dims();
    let flat = scores.into_data().try_to_vec::<f32>().unwrap();
    flat.chunks(width).map(<[f32]>::to_vec).collect()
}

fn apart(ours: &[Vec<f32>], theirs: &[Vec<f32>]) -> f32 {
    assert_eq!(ours.len(), theirs.len());
    ours.iter()
        .zip(theirs)
        .flat_map(|(a, b)| {
            assert_eq!(a.len(), b.len());
            a.iter().zip(b).map(|(a, b)| (a - b).abs())
        })
        .fold(0.0, f32::max)
}

fn best(row: &[f32]) -> i64 {
    let mut best = 0;
    for (index, score) in row.iter().enumerate() {
        if *score > row[best] {
            best = index;
        }
    }
    best as i64
}

#[test]
fn a_whole_prompt_scores_as_the_reference_scores_it() {
    let (reference, model) = (reference(), model(&settings(InklingSettings::default().expert_cache_bytes)));
    let mut state = model.new_state();
    let hidden = model.read_row(model.embed_row(ids(&reference.prompt)), &mut state).unwrap();
    let difference = apart(&rows(model.scores(hidden)), &reference.prompt_scores);
    println!("whole prompt: {difference:e} from the reference");
    assert!(difference < TOLERANCE, "{difference}");
    assert_eq!(model.position(&state), reference.prompt.len());
}

#[test]
fn a_cached_greedy_continuation_matches_token_for_token() {
    let (reference, model) = (reference(), model(&settings(0)));
    let mut state = model.new_state();
    let mut ours = Vec::new();
    let mut at = 0;
    for piece in [1, 2, 5, 17, 15] {
        let hidden = model.read_row(model.embed_row(ids(&reference.prompt[at..at + piece])), &mut state).unwrap();
        ours.extend(rows(model.scores(hidden)));
        at += piece;
    }
    assert_eq!(at, reference.prompt.len());
    let difference = apart(&ours, &reference.prompt_scores);
    println!("prompt in pieces: {difference:e} from the reference");
    assert!(difference < TOLERANCE, "{difference}");

    let (mut last, mut continuation, mut scores) = (ours.pop().unwrap(), Vec::new(), Vec::new());
    for _ in 0..reference.continuation.len() {
        let token = best(&last);
        continuation.push(token);
        let input = Tensor::<2, Int>::from_data(TensorData::new(vec![token], [1, 1]), &device());
        last = model.read(input, &mut state).unwrap().into_data().try_to_vec::<f32>().unwrap();
        scores.push(last.clone());
    }
    assert_eq!(continuation, reference.continuation);
    let difference = apart(&scores, &reference.continuation_scores);
    println!("continuation: {difference:e} from the reference");
    assert!(difference < TOLERANCE, "{difference}");
    assert_eq!(model.position(&state), reference.prompt.len() + reference.continuation.len());
}

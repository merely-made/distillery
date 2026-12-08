// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What drafting buys on this machine (inkling-body P5's done-condition):
//! the published checkpoint on the discrete GPU with the settings
//! `decision_inkling.rs` uses, greedy, on two chat prompts rendered by the
//! shipped template, with the head off, on the CPU, or on the body's device.
//! Exact match, so every drafted run must commit the tokens the run with the
//! head off commits.
//!
//! One placement per process, since a run that does not fit in VRAM may not
//! come back:
//!
//! `ESP_INKLING_DIR=/path/to/Inkling-2-Mini ESP_INKLING_DRAFT=off cargo test --release -p esp --features inkling,decoder-flex,decoder-wgpu,chat-template --test inkling_draft_measure -- --ignored --nocapture`
//!
//! `ESP_INKLING_DRAFT` is off (run first: it records the tokens the others
//! are held to), cpu or body. `ESP_INKLING_MEASURE_TOKENS` is the new tokens
//! asked for (96), `ESP_INKLING_EXPERT_CACHE_GB` the device expert budget
//! (3), `ESP_INKLING_MEASURE_OUT` the directory the table and the off run's
//! tokens go to (`Code/testing/distillery`).

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use burn::tensor::{Device, Int, Tensor};
use esp::infer::InferError;
use esp::infer::chat::ChatMessage;
use esp::infer::decoder::{Body, ImageSlot, TokenPicker, generate_ids_with};
use esp::infer::inkling::{
    Checkpoint, Counts, DraftPlacement, Image, InklingConfig, InklingModel, InklingSettings, InklingState, chat_template,
};
use tokenizers::Tokenizer;

/// The scores fixture's chat question, and an ordinary task that runs long.
const PROMPTS: [(&str, &str); 2] = [
    ("planet", "Name the largest planet in the solar system."),
    (
        "gears",
        "Explain in two or three paragraphs how the gears on a bicycle make it easier to ride up a steep hill, and \
         when a rider should change gear.",
    ),
];

fn env_number(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |value| value.parse().expect("a whole number"))
}

/// The model, with each draft it makes kept beside the position it was made at.
struct Logged {
    inner: InklingModel,
    drafts: Mutex<Vec<(usize, Vec<u32>)>>,
}

impl Body for Logged {
    type State = InklingState;
    fn device(&self) -> Device {
        self.inner.device()
    }
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn context_window(&self) -> usize {
        self.inner.context_window()
    }
    fn eos_token_ids(&self) -> &[u32] {
        self.inner.eos_token_ids()
    }
    fn new_state(&self) -> InklingState {
        self.inner.new_state()
    }
    fn position(&self, state: &InklingState) -> usize {
        self.inner.position(state)
    }
    fn embed(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        self.inner.embed(ids)
    }
    fn read_embedded(&self, input: Tensor<3>, state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        self.inner.read_embedded(input, state)
    }
    fn image_slot(&self, image: &Image) -> Result<ImageSlot, InferError> {
        self.inner.image_slot(image)
    }
    fn read_prompt(&self, ids: Tensor<2, Int>, images: &[Image], state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        self.inner.read_prompt(ids, images, state)
    }
    fn rewind(&self, state: &mut InklingState, position: usize) -> usize {
        self.inner.rewind(state, position)
    }
    fn read_rows(&self, ids: Tensor<2, Int>, state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        self.inner.read_rows(ids, state)
    }
    fn drafts(&self) -> bool {
        self.inner.drafts()
    }
    fn draft(&self, state: &InklingState, anchor: u32, choose: &mut dyn FnMut(&[f32]) -> u32) -> Result<Vec<u32>, InferError> {
        let drafted = Body::draft(&self.inner, state, anchor, choose)?;
        self.drafts.lock().unwrap().push((self.inner.position(state), drafted.clone()));
        Ok(drafted)
    }
}

/// Peak `memory.used` of GPU 0 by `nvidia-smi`, polled every second.
struct VramPeak {
    peak: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn vram_used() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

impl VramPeak {
    fn start() -> Self {
        let (peak, stop) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
        let (p, s) = (Arc::clone(&peak), Arc::clone(&stop));
        let thread = std::thread::spawn(move || {
            while !s.load(Relaxed) {
                if let Some(used) = vram_used() {
                    p.fetch_max(used, Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        });
        Self { peak, stop, thread: Some(thread) }
    }

    fn take(&mut self) -> u64 {
        self.peak.swap(0, Relaxed)
    }
}

impl Drop for VramPeak {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Leading drafts of each logged draft that the run committed, by count.
fn accepted(drafts: &[(usize, Vec<u32>)], committed: &[u32]) -> (usize, usize, [usize; 8]) {
    let (mut proposed, mut kept, mut histogram) = (0, 0, [0usize; 8]);
    for (at, drafted) in drafts {
        let followed = drafted.iter().zip(committed.get(at + 1..).unwrap_or(&[])).take_while(|(a, b)| a == b).count();
        proposed += drafted.len();
        kept += followed;
        histogram[followed.min(7)] += 1;
    }
    (proposed, kept, histogram)
}

#[test]
#[ignore = "needs ESP_INKLING_DIR with mtp.safetensors, the discrete GPU, most of the RAM and many minutes"]
fn what_drafting_buys_on_the_laptop_gpu() {
    let directory = PathBuf::from(std::env::var_os("ESP_INKLING_DIR").expect("ESP_INKLING_DIR must be set"));
    let (placement, label) = match std::env::var("ESP_INKLING_DRAFT").as_deref() {
        Ok("off") | Err(_) => (DraftPlacement::Off, "off"),
        Ok("cpu") => (DraftPlacement::Cpu, "cpu"),
        Ok("body") => (DraftPlacement::Body, "body"),
        Ok(other) => panic!("ESP_INKLING_DRAFT is off, cpu or body, not {other}"),
    };
    let max_new = env_number("ESP_INKLING_MEASURE_TOKENS", 96);
    let gigabytes = env_number("ESP_INKLING_EXPERT_CACHE_GB", 3);
    let out = std::env::var_os("ESP_INKLING_MEASURE_OUT")
        .map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../../testing/distillery"), PathBuf::from);
    let tokens_file = out.join("p5_measure_off_tokens.json");

    let template = chat_template(&directory).unwrap();
    let tokenizer = Tokenizer::from_file(directory.join("tokenizer.json")).unwrap();
    let prompts: Vec<(&str, Vec<u32>)> = PROMPTS
        .iter()
        .map(|(name, question)| {
            let rendered = template.render(&[ChatMessage::new("user", *question)], &serde_json::Value::Null).unwrap();
            (*name, tokenizer.encode(rendered.as_str(), false).unwrap().get_ids().to_vec())
        })
        .collect();

    let idle = vram_used();
    println!("VRAM in use before loading: {idle:?} MiB");
    let mut vram = VramPeak::start();
    let config = InklingConfig::from_json_bytes(&std::fs::read(directory.join("config.json")).unwrap()).unwrap();
    let checkpoint = Checkpoint::open(&directory, &config).unwrap();
    let device = Device::wgpu(esp::infer::decoder::best_gpu().expect("a discrete or integrated GPU").0);
    let settings = InklingSettings { draft: placement, ..InklingSettings::gpu(gigabytes << 30, 0) };
    let started = Instant::now();
    let inner = InklingModel::load(checkpoint, &settings, &device).unwrap();
    let load_seconds = started.elapsed().as_secs_f64();
    let head = inner.head_opened();
    println!("{label}: loaded in {load_seconds:.1} s, head {head:?}, peak VRAM {} MiB", vram.take());
    let counters = inner.counters();
    let model = Logged { inner, drafts: Mutex::new(Vec::new()) };

    let recorded: Option<serde_json::Value> = std::fs::read(&tokens_file).ok().map(|bytes| serde_json::from_slice(&bytes).unwrap());
    let mut produced = serde_json::Map::new();
    let mut table = Vec::new();
    for (name, prompt) in &prompts {
        model.drafts.lock().unwrap().clear();
        vram.take();
        let start = counters.counts();
        let mut at_first: Option<(Instant, Counts)> = None;
        let started = Instant::now();
        let tokens = generate_ids_with(&model, prompt, max_new, model.eos_token_ids(), &mut TokenPicker::Greedy, &mut |_| {
            at_first.get_or_insert_with(|| (Instant::now(), counters.counts()));
            ControlFlow::Continue(())
        });
        let ended = Instant::now();
        let peak = vram.take();
        let (first_at, first_counts) = at_first.expect("a token");
        let prompt_seconds = (first_at - started).as_secs_f64();
        let generation_seconds = (ended - first_at).as_secs_f64();
        let used: Counts = counters.counts().since(&first_counts);
        let prompt_read = first_counts.since(&start);
        let committed: Vec<u32> = prompt.iter().chain(&tokens).copied().collect();
        let (proposed, kept, histogram) = accepted(&model.drafts.lock().unwrap(), &committed);

        let same = match recorded.as_ref().and_then(|tokens| tokens.get(*name)) {
            Some(off) => {
                let off: Vec<u32> = serde_json::from_value(off.clone()).unwrap();
                assert_eq!(tokens, off, "{label}, {name}: the drafted run commits other tokens than the run with the head off");
                "yes"
            }
            None if placement == DraftPlacement::Off => "(is off)",
            None => panic!("no off run recorded in {}: run ESP_INKLING_DRAFT=off first", tokens_file.display()),
        };
        produced.insert((*name).into(), serde_json::json!(tokens));
        let text = tokenizer.decode(&tokens, false).unwrap();
        println!("{label}, {name}: {} prompt tokens, {} new: {text:?}", prompt.len(), tokens.len());
        let line = format!(
            "{label:5} {name:7} {:>4} {:>4} {same:>8} {prompt_seconds:>7.1} {generation_seconds:>8.1} {:>6.3} {:>5} {:>5} {:>6} {:>8} {:>8} {:>26} {:>7.1} {:>7.1} {:>6}",
            prompt.len(),
            tokens.len(),
            (tokens.len().saturating_sub(1)) as f64 / generation_seconds,
            used.reads,
            used.rows,
            used.drafts,
            proposed,
            kept,
            format!("{histogram:?}"),
            used.draft_nanos as f64 / 1e9,
            used.read_nanos as f64 / 1e9,
            peak,
        );
        println!("  prompt read: {} call(s), {} rows, {:.1} s in reads", prompt_read.reads, prompt_read.rows, prompt_read.read_nanos as f64 / 1e9);
        table.push(line);
    }
    drop(vram);

    let header = format!(
        "{:5} {:7} {:>4} {:>4} {:>8} {:>7} {:>8} {:>6} {:>5} {:>5} {:>6} {:>8} {:>8} {:>26} {:>7} {:>7} {:>6}",
        "head", "prompt", "in", "new", "same", "ttft s", "gen s", "tok/s", "reads", "rows", "drafts", "proposed", "accepted",
        "accepted per draft 0..7", "draft s", "read s", "VRAM"
    );
    let notes = format!(
        "# {label}: load {load_seconds:.1} s, head {head:?}, VRAM before load {idle:?} MiB, {gigabytes} GiB of experts, {max_new} tokens asked.\n\
         # ttft: prompt read and first choice; gen s, tok/s, reads, rows, drafts, draft s and read s cover the tokens after the first.\n\
         # read s is wall time inside main-model reads (device work still queued at return falls outside); VRAM is the peak MiB over the run.\n"
    );
    let block = format!("{notes}{header}\n{}\n", table.join("\n"));
    println!("\n{block}");
    std::fs::create_dir_all(&out).unwrap();
    let path = out.join("p5_measure.txt");
    let mut previous = std::fs::read_to_string(&path).unwrap_or_default();
    previous.push_str(&block);
    std::fs::write(&path, previous).unwrap();
    if placement == DraftPlacement::Off {
        std::fs::write(&tokens_file, serde_json::to_vec_pretty(&produced).unwrap()).unwrap();
    }
    println!("written to {}", path.display());
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A journaled run with images resumes when the caller supplies matching
//! pixels (inkling-body D25, D32, D37), and the journal never holds them.

#![cfg(feature = "inference-model")]
use distillery::inference::durable::PersonaRunJournal;
use distillery::inference::*;
use eidetic::typed::TypedPayload;
use esp::infer::decoder::{DecoderDevice, DecoderProvider};
use esp::infer::image::{Image, PixelFormat};
use esp::infer::prompt::{PromptTemplate, SessionProvider};
use esp::infer::provider::{GenerationCheckpoint, SessionIdentity};
use esp::infer::{BoundModelSession, ModelSession};
use esp::infer::{GenerationRequest, InferError};
use esp_test_support::decoder as fixture;
use muniment::RedbBackend;
use personae::Ed25519Keypair;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The fixture decoder behind a front that takes images: each image adds one
/// word chosen by its hash to the prompt, so the output depends on the images.
struct Seeing(SessionProvider<DecoderProvider>);

fn session_provider() -> SessionProvider<DecoderProvider> {
    let decoder = DecoderProvider::from_bytes(
        fixture::CONFIG_JSON.as_bytes(),
        fixture::tokenizer_json().as_bytes(),
        &fixture::weights_bytes(),
        "fixture",
        "burn-ndarray",
        &DecoderDevice::flex(),
    )
    .unwrap();
    let mut template = PromptTemplate::from_bytes(esp_test_support::SMOLLM2_INSTRUCT_V1).unwrap();
    template.bos.clear();
    template.eos.clear();
    template.system_prompt.clear();
    template.user.prefix.clear();
    template.user.suffix = " ".into();
    template.assistant.prefix.clear();
    template.assistant.suffix.clear();
    template.stop.clear();
    let bytes = template.serialize_to_bytes().unwrap();
    let session = ModelSession {
        base_model_ref: eidetic::ManifestId::of_blob(&fixture::weights_bytes()),
        model_id: "fixture".into(),
        tokenizer_ref: eidetic::ManifestId::of_blob(fixture::tokenizer_json().as_bytes()),
        prompt_template_hash: eidetic::Hash::of(&bytes),
        quantization: None,
        loader: "burn-ndarray".into(),
        adapters: Vec::new(),
    };
    let bound = BoundModelSession::bind(session, decoder).unwrap();
    SessionProvider::new(bound, bytes, 8).unwrap()
}

fn provider() -> Box<dyn InferenceProvider> {
    Box::new(Seeing(session_provider()))
}

impl Seeing {
    /// The request the fixture sees: image words in the prompt, no images.
    fn plain(request: &GenerationRequest) -> GenerationRequest {
        let mut inner = request.clone();
        for image in &request.images {
            inner.prompt.push_str(&format!(" t{}", 1 + image.hash()[0] % 30));
        }
        inner.images.clear();
        inner
    }
}

impl InferenceProvider for Seeing {
    fn capability(&self) -> &esp::infer::ModelCapability {
        self.0.capability()
    }
    fn session_identity(&self) -> Option<SessionIdentity> {
        self.0.session_identity()
    }
    fn generate_streaming(
        &self,
        request: &GenerationRequest,
        on_token: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<String, InferError> {
        request.require_pixels()?;
        self.0.generate_streaming(&Self::plain(request), on_token)
    }
    fn generate_checkpointed(
        &self,
        request: &GenerationRequest,
        resume: Option<&GenerationCheckpoint>,
        commit: &mut dyn FnMut(&GenerationCheckpoint) -> Result<(), InferError>,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<GenerationCheckpoint, InferError> {
        request.require_pixels()?;
        let recorded: Vec<Image> = request.images.iter().map(Image::record).collect();
        let inner_resume = resume.map(|cp| {
            let mut cp = cp.clone();
            cp.request.images.clear();
            cp
        });
        let mut done = self.0.generate_checkpointed(
            &Self::plain(request),
            inner_resume.as_ref(),
            &mut |cp| {
                let mut outer = cp.clone();
                outer.request.images = recorded.clone();
                commit(&outer)?;
                std::thread::sleep(Duration::from_millis(12));
                Ok(())
            },
            stop,
        )?;
        done.request.images = recorded;
        Ok(done)
    }
}

fn picture(width: usize, height: usize, salt: u8) -> Image {
    let bytes = (0..width * height * 3).map(|i| (i as u8).wrapping_mul(7).wrapping_add(salt)).collect();
    Image::new(width, height, PixelFormat::Rgb, bytes).unwrap()
}
fn right() -> Vec<Image> {
    vec![picture(4, 4, 0x41), picture(4, 4, 0x93)]
}
fn ask() -> AskRequestV1 {
    AskRequestV1 { run: "one".into(), question: "t1 t5".into() }
}
fn sample(images: Vec<Image>) -> GenerationRequest {
    GenerationRequest {
        prompt: "t1 t5".into(),
        max_tokens: 8,
        temperature: 0.85,
        top_p: Some(0.95),
        seed: Some(42),
        images,
        ..Default::default()
    }
}
fn wait(lane: &InferenceLane, test: impl Fn(&RunV1) -> bool) -> RunV1 {
    let end = Instant::now() + Duration::from_secs(15);
    loop {
        if let Some(run) = lane.runs().runs.first().filter(|run| test(run)) {
            return run.clone();
        }
        assert!(Instant::now() < end, "timed out: {:?}", lane.runs());
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn author() -> Ed25519Keypair {
    Ed25519Keypair::from_seed([0x29; 32])
}
fn journal(path: &Path) -> Arc<PersonaRunJournal<RedbBackend>> {
    Arc::new(PersonaRunJournal::new(RedbBackend::open(path).unwrap(), [7; 32], mesh::MeshAuthor::in_process(&author()), [0x2a; 32], mesh::Writers::default(), "device-a".into(), [9; 32]))
}
fn open(journal: &Arc<PersonaRunJournal<RedbBackend>>) -> InferenceLane {
    InferenceLane::try_open_with_journal(8, || Ok(provider()), Some(journal.clone())).unwrap()
}
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|window| window == needle)
}
/// A run of 24 pixel bytes of the first image, raw and as JSON would write it.
fn needles() -> [Vec<u8>; 2] {
    let run = right()[0].clone();
    let run = &picture_bytes(&run)[6..30];
    let json = run.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    [run.to_vec(), json.into_bytes()]
}
fn picture_bytes(image: &Image) -> Vec<u8> {
    image.bytes().to_vec()
}

#[test]
fn a_reloaded_image_run_resumes_only_with_matching_images_and_the_journal_holds_no_pixels() {
    // The search can see a run when it is there.
    let [raw, json] = needles();
    assert!(contains(&picture_bytes(&right()[0]), &raw));
    assert!(contains(&serde_json::to_vec(&picture_bytes(&right()[0])).unwrap(), &json));

    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("asks.redb");
    let first = journal(&path);
    let lane = open(&first);
    lane.ask_with_generation(ask(), sample(right())).unwrap();
    wait(&lane, |run| run.tokens >= 3);
    lane.close().unwrap();
    let paused = lane.runs().runs[0].clone();
    assert_eq!(paused.state, RunStateV1::Paused);
    drop(lane);
    drop(first);

    let second = journal(&path);
    let lane = open(&second);
    // Reloaded without pixels: it waits, it does not run or fail.
    std::thread::sleep(Duration::from_millis(150));
    let held = lane.runs().runs[0].clone();
    assert_eq!(held.state, RunStateV1::Paused);
    assert_eq!(held.tokens, paused.tokens);

    let swapped = vec![picture(4, 4, 0x93), picture(4, 4, 0x41)];
    let changed = vec![picture(4, 4, 0x41), picture(4, 4, 0x94)];
    let resized = vec![picture(4, 4, 0x41), picture(2, 8, 0x93)];
    let few = vec![picture(4, 4, 0x41)];
    for (name, images) in [("swapped", swapped), ("changed", changed), ("resized", resized), ("few", few), ("none", vec![])] {
        let refused = lane.resume_with_images("one", "images", &images);
        assert!(matches!(refused, Err(InferenceLaneError::Images(_))), "{name}: {refused:?}");
        let now = lane.runs().runs[0].clone();
        assert_eq!(now.state, RunStateV1::Paused, "{name}");
        assert_eq!(now.continuations, held.continuations, "{name}");
    }
    // The plain call refuses too, by name, and does not queue the run.
    assert!(matches!(lane.resume("one", "manual"), Err(InferenceLaneError::Images(_))));
    assert_eq!(lane.runs().runs[0].state, RunStateV1::Paused);

    lane.resume_with_images("one", "images", &right()).unwrap();
    let run = wait(&lane, |run| run.state.is_terminal());

    // Same tokens as a run that was never interrupted.
    let expected =
        provider().generate_checkpointed(&sample(right()), None, &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!(run.state, RunStateV1::Finished, "{run:?}");
    assert_eq!(run.text, expected.text);
    assert_eq!(run.tokens, expected.token_ids.len());
    assert_eq!(run.continuations.last().unwrap().reason, "images");
    let other = provider()
        .generate_checkpointed(&sample(vec![picture(4, 4, 0x41), picture(4, 4, 0x94)]), None, &mut |_| Ok(()), &mut || false)
        .unwrap();
    assert_ne!(other.token_ids, expected.token_ids, "the images must change the output");
    let cp = second.retained_record("one").unwrap().checkpoint_blob.unwrap();
    let kept: GenerationCheckpoint = serde_json::from_slice(&second.resolve_evidence_blob(cp).unwrap().unwrap()).unwrap();
    assert_eq!(kept.token_ids, expected.token_ids);

    // No pixels in what was kept: every record, the evidence, the sealed ops.
    let mut clear = Vec::new();
    for record in second.load().unwrap() {
        clear.push(serde_json::to_vec(&record).unwrap());
    }
    let evidence = second.retained_record("one").unwrap();
    clear.push(serde_json::to_vec(&evidence).unwrap());
    clear.push(second.resolve_evidence_blob(evidence.question_blob).unwrap().unwrap());
    clear.push(second.resolve_evidence_blob(evidence.checkpoint_blob.unwrap()).unwrap().unwrap());
    assert!(clear.iter().any(|bytes| contains(bytes, b"\"images\"")), "the records name the images");
    let ops = pollster::block_on(second.operations()).unwrap();
    assert!(!ops.is_empty());
    for op in &ops {
        let body = op.body.as_ref().unwrap().as_bytes();
        assert!(body.len() < 1024 * 1024, "{} bytes", body.len());
        clear.push(body.to_vec());
    }
    for bytes in &clear {
        for needle in [&raw, &json] {
            assert!(!contains(bytes, needle));
        }
    }
    lane.close().unwrap();
    drop(lane);
    drop(second);
    let file = std::fs::read(&path).unwrap();
    assert!(!contains(&file, &raw) && !contains(&file, &json));
}

#[test]
fn a_run_without_images_still_resumes_with_the_old_call() {
    let temp = tempfile::tempdir().unwrap();
    let journal = journal(&temp.path().join("asks.redb"));
    let lane = open(&journal);
    lane.ask_with_generation(ask(), sample(Vec::new())).unwrap();
    wait(&lane, |run| run.tokens >= 3);
    lane.pause("one", "manual").unwrap();
    wait(&lane, |run| run.state == RunStateV1::Paused);
    lane.resume("one", "manual").unwrap();
    let run = wait(&lane, |run| run.state.is_terminal());
    let expected = provider().generate_checkpointed(&sample(Vec::new()), None, &mut |_| Ok(()), &mut || false).unwrap();
    assert_eq!(run.state, RunStateV1::Finished);
    assert_eq!(run.text, expected.text);
    lane.close().unwrap();
}

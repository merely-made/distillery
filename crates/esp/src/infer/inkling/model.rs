pub(super) mod drafting;
mod rewind;
mod route;
pub(crate) mod stack;
mod staged;

use burn::tensor::{Device, IndexingUpdateOp, Int, Tensor, TensorData};

use super::draft::{Draft, DraftState, Drafter};
use super::draft_markov::argmax;
use super::experts::Experts;
use super::held::Weight;
use super::image::Image;
use super::probe::{self, Cat};
use super::ops::{norm, softcap};
use super::stage::{InklingStages, StagePass};
use super::weights::{Span, Weights};
use super::vision_hold::Vision;
use super::{Checkpoint, InklingConfig, InklingSettings};
use crate::infer::InferError;
use crate::infer::decoder::body::{Body, ImageSlot};
use stack::{Slot, Stack, Step};

enum Layers {
    Local(Stack),
    Staged(Box<dyn InklingStages>),
}

pub struct InklingModel {
    config: InklingConfig,
    device: Device,
    weights: Weights,
    layers: Layers,
    experts: Experts,
    vision: Vision,
    drafter: Option<Drafter>,
    eos: [u32; 1],
    spare: usize,
    counters: std::sync::Arc<drafting::Counters>,
}

#[derive(Clone)]
pub struct InklingState {
    position: usize,
    slots: Vec<Slot>,
    draft: Option<DraftState>,
    run: u64,
}

const UNEMBED_SLICE: usize = 32_768;

pub(super) fn backend(error: impl std::fmt::Debug) -> InferError {
    InferError::Backend(format!("inkling: {error:?}"))
}

impl InklingModel {
    pub fn load(checkpoint: Checkpoint, settings: &InklingSettings, device: &Device) -> Result<Self, InferError> {
        Self::open(checkpoint, settings, device, None)
    }

    fn open(
        mut checkpoint: Checkpoint,
        settings: &InklingSettings,
        device: &Device,
        stages: Option<Box<dyn InklingStages>>,
    ) -> Result<Self, InferError> {
        let config = checkpoint.config().clone();
        let spare = settings.rewind_depth.unwrap_or_else(|| config.mtp_config.as_ref().map_or(0, |head| head.block_size));
        let layers = match stages {
            Some(stages) => Layers::Staged(stages),
            None => {
                let range = 0..config.text_config.num_hidden_layers;
                let weights = Span::read(&mut checkpoint, device, settings.ordinary, range)?;
                Layers::Local(Stack { config: config.clone(), device: device.clone(), weights, spare })
            }
        };
        let weights = Weights::read(&mut checkpoint, device, settings.ordinary)?;
        let drafter = Drafter::open(&mut checkpoint, settings, spare, device)?;
        let experts = Experts::new(
            checkpoint,
            settings.expert_cache_bytes,
            settings.expert_host_cache_bytes,
            settings.experts,
            device.clone(),
        );
        let vision = Vision::new(settings, &config, device);
        vision.open(&experts)?;
        let counters = Default::default();
        Ok(Self { eos: [config.eos_token_id], experts, vision, drafter, config, device: device.clone(), weights, layers, spare, counters })
    }

    pub fn config(&self) -> &InklingConfig {
        &self.config
    }

    pub fn embed_row(&self, ids: Tensor<1, Int>) -> Tensor<2> {
        let _span = probe::span(Cat::Embed);
        let ids = ids.into_data().convert::<i64>().try_to_vec::<i64>().expect("token ids read back");
        let hidden = self.config.text_config.hidden_size;
        let mut rows = Vec::with_capacity(ids.len() * hidden);
        for id in &ids {
            rows.extend(self.weights.embed.row(*id).unwrap_or_else(|| panic!("inkling: token {id} is outside the vocabulary")));
        }
        let rows = Tensor::from_data(TensorData::new(rows, [ids.len(), hidden]), &self.device);
        norm(rows, &self.weights.embed_norm, self.config.text_config.rms_norm_eps)
    }

    pub fn image_tokens(&self, image: &Image) -> Result<usize, InferError> {
        self.vision.tokens(image)
    }

    #[doc(hidden)]
    pub fn image_rows(&self, images: &[Image]) -> Result<Tensor<2>, InferError> {
        images.iter().try_for_each(|image| self.vision.tokens(image).map(drop))?;
        self.vision.rows(&self.experts, images)
    }

    pub fn embed_with_images(&self, ids: Tensor<1, Int>, images: &[Image]) -> Result<Tensor<2>, InferError> {
        if images.iter().any(|image| !image.has_pixels()) {
            return Err(InferError::InvalidRequest("inkling: an image holds no pixels".into()));
        }
        let placeholder = i64::from(self.config.image_token_id);
        let at: Vec<i64> = ids
            .clone()
            .into_data()
            .convert::<i64>()
            .try_to_vec::<i64>()
            .map_err(backend)?
            .iter()
            .enumerate()
            .filter(|(_, id)| **id == placeholder)
            .map(|(position, _)| position as i64)
            .collect();
        let rows = self.embed_row(ids);
        if images.is_empty() && at.is_empty() {
            return Ok(rows);
        }
        let tokens = images.iter().map(|image| self.vision.tokens(image)).sum::<Result<usize, _>>()?;
        if tokens != at.len() {
            return Err(InferError::InvalidRequest(format!(
                "inkling: {} placeholders for {} images that take {tokens} image tokens",
                at.len(),
                images.len()
            )));
        }
        let [count, hidden] = rows.dims();
        let image_rows = self.vision.rows(&self.experts, images)?;
        let mut keep = vec![1.0f32; count];
        for &position in &at {
            keep[position as usize] = 0.0;
        }
        let keep = Tensor::<2>::from_data(TensorData::new(keep, [count, 1]), &self.device);
        let place = Tensor::<1, Int>::from_data(TensorData::new(at, [tokens]), &self.device);
        let images = Tensor::<2>::zeros([count, hidden], &self.device).select_assign(0, place, image_rows, IndexingUpdateOp::Add);
        Ok(rows * keep + images)
    }

    pub fn read_row(&self, input: Tensor<2>, state: &mut InklingState) -> Result<Tensor<2>, InferError> {
        self.read_row_features(input, state).map(|(out, _)| out)
    }

    #[doc(hidden)]
    pub fn read_row_features(
        &self,
        input: Tensor<2>,
        state: &mut InklingState,
    ) -> Result<(Tensor<2>, Option<Tensor<3>>), InferError> {
        let _span = probe::span(Cat::Other);
        let text = &self.config.text_config;
        let [tokens, hidden] = input.dims();
        if tokens == 0 || hidden != text.hidden_size {
            return Err(InferError::InvalidRequest(format!("inkling: input is {tokens} by {hidden}")));
        }
        if state.position + tokens > text.model_max_length {
            return Err(InferError::InvalidRequest("inkling: past the context window".into()));
        }
        let _counted = self.count_read(tokens);
        let first = state.position;
        let wanted = match (&self.drafter, &state.draft) {
            (Some(drafter), Some(_)) => drafter.captured_visits(),
            _ => &[],
        };
        let pass = StagePass { hidden: input, saved: Vec::new(), captured: Vec::new(), finished: false };
        let pass = match &self.layers {
            Layers::Local(stack) => {
                let mut step = Step::new(text, first, tokens, self.spare, &self.device);
                stack.run(&self.experts, pass, &mut state.slots, &mut step, wanted)?
            }
            Layers::Staged(stages) => self.staged_read(stages.as_ref(), pass, state, !wanted.is_empty())?,
        };
        if !pass.finished || pass.captured.len() != wanted.len() || pass.hidden.dims() != [tokens, hidden] {
            return Err(InferError::Backend("inkling: the layers answered with a different shape".into()));
        }
        state.position += tokens;

        let (out, mut captured) = (pass.hidden, pass.captured);
        let features = match (&self.drafter, &mut state.draft) {
            (Some(drafter), Some(draft)) => {
                captured.push(out.clone());
                let features = Tensor::stack::<3>(captured, 1);
                drafter.append(draft, features.clone(), first);
                Some(features)
            }
            _ => None,
        };
        Ok((out, features))
    }

    pub fn draft(&self, state: &InklingState, anchor: u32) -> Result<Draft, InferError> {
        self.draft_by(state, anchor, &mut argmax)
    }

    pub fn draft_with(
        &self,
        state: &InklingState,
        anchor: u32,
        choose: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Result<Vec<u32>, InferError> {
        self.draft_by(state, anchor, choose).map(|draft| draft.tokens)
    }

    fn draft_by(&self, state: &InklingState, anchor: u32, choose: &mut dyn FnMut(&[f32]) -> u32) -> Result<Draft, InferError> {
        let (Some(drafter), Some(draft)) = (&self.drafter, &state.draft) else {
            return Err(InferError::Unsupported {
                feature: "inkling drafting".into(),
                detail: "the prediction head is off (InklingSettings::draft)".into(),
            });
        };
        if anchor as usize >= self.vocab_size() {
            return Err(InferError::InvalidRequest(format!("inkling: token {anchor} is outside the vocabulary")));
        }
        let ids = Tensor::<1, Int>::from_data(TensorData::new(vec![i64::from(anchor)], [1]), &self.device);
        drafter.draft(draft, state.position, anchor, self.embed_row(ids), |rows| self.logits(rows), choose)
    }

    pub fn scores(&self, hidden: Tensor<2>) -> Tensor<2> {
        softcap(self.logits(hidden), self.config.text_config.final_logit_softcapping)
    }

    fn logits(&self, hidden: Tensor<2>) -> Tensor<2> {
        let _span = probe::span(Cat::Scores);
        let unembed: &Weight = &self.weights.unembed;
        let width = unembed.width();
        let parts = (0..width)
            .step_by(UNEMBED_SLICE)
            .map(|from| hidden.clone().matmul(unembed.columns(from, (from + UNEMBED_SLICE).min(width))))
            .collect();
        Tensor::cat(parts, 1)
    }
}

impl Body for InklingModel {
    type State = InklingState;

    fn device(&self) -> Device {
        self.device.clone()
    }
    fn vocab_size(&self) -> usize {
        self.config.text_config.unpadded_vocab_size
    }
    fn context_window(&self) -> usize {
        self.config.text_config.model_max_length
    }
    fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }
    fn new_state(&self) -> InklingState {
        let slots = match &self.layers {
            Layers::Local(stack) => stack.slots(),
            Layers::Staged(_) => 0,
        };
        InklingState {
            position: 0,
            slots: vec![Slot::default(); slots],
            draft: self.drafter.as_ref().map(Drafter::new_state),
            run: staged::next_run(),
        }
    }
    fn position(&self, state: &InklingState) -> usize {
        state.position
    }
    fn rewind(&self, state: &mut InklingState, position: usize) -> usize {
        self.rewind_state(state, position)
    }
    fn read_rows(&self, ids: Tensor<2, Int>, state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        self.read_all_rows(ids, state)
    }
    fn drafts(&self) -> bool {
        self.drafter.is_some()
    }
    fn draft(&self, state: &InklingState, anchor: u32, choose: &mut dyn FnMut(&[f32]) -> u32) -> Result<Vec<u32>, InferError> {
        self.step_draft(state, anchor, choose)
    }
    fn embed(&self, ids: Tensor<2, Int>) -> Tensor<3> {
        let [rows, tokens] = ids.dims();
        self.embed_row(ids.reshape([rows * tokens])).reshape([rows, tokens, self.config.text_config.hidden_size])
    }
    fn image_slot(&self, image: &Image) -> Result<ImageSlot, InferError> {
        Ok(ImageSlot { placeholder: self.config.image_token_id, tokens: self.vision.tokens(image)? })
    }
    fn read_prompt(&self, ids: Tensor<2, Int>, images: &[Image], state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        let [rows, tokens] = ids.dims();
        if rows != 1 {
            return Err(InferError::InvalidRequest("inkling: one row at a time".into()));
        }
        let hidden = self.config.text_config.hidden_size;
        let input = self.embed_with_images(ids.reshape([tokens]), images)?;
        self.read_embedded(input.reshape([1, tokens, hidden]), state)
    }
    fn read_embedded(&self, input: Tensor<3>, state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        let [rows, tokens, hidden] = input.dims();
        if rows != 1 {
            return Err(InferError::InvalidRequest("inkling: one row at a time".into()));
        }
        let read = self.read_row(input.reshape([tokens, hidden]), state)?;
        let last = read.slice([tokens - 1..tokens, 0..hidden]);
        Ok(self.scores(last).reshape([1, 1, self.vocab_size()]))
    }
}

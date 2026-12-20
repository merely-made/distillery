use burn::tensor::{Device, Tensor, TensorData};

use super::draft_block::{DraftLayer, Rotation, Shape};
use super::draft_config::DraftConfig;
use super::draft_markov::MarkovHead;
use super::ops::{cut, norm};
use super::vision_hold::cpu;
use super::{Checkpoint, InklingSettings};
use crate::infer::InferError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftPlacement {
    Off,
    Cpu,
    Body,
}

pub struct Draft {
    pub tokens: Vec<u32>,
    pub hidden: Tensor<2>,
    pub base_logits: Tensor<2>,
    pub logits: Tensor<2>,
    pub states: Tensor<2>,
}

#[derive(Clone)]
pub(super) struct DraftState {
    keys: Vec<Option<Tensor<3>>>,
    values: Vec<Option<Tensor<3>>>,
    f_rnn: Option<Tensor<2>>,
}

pub(super) struct Drafter {
    config: DraftConfig,
    placement: DraftPlacement,
    device: Device,
    body: Device,
    shape: Shape,
    layers: Vec<DraftLayer>,
    norm: Tensor<1>,
    mask: Tensor<1>,
    alpha: Vec<Tensor<3>>,
    markov: MarkovHead,
    softcap: f64,
    spare: usize,
    opened: Opened,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Opened {
    pub seconds: f64,
    pub fold_seconds: f64,
    pub bytes: usize,
}

fn joined<const D: usize>(past: Option<Tensor<D>>, new: Tensor<D>, axis: usize, keep: Option<usize>) -> Tensor<D> {
    let all = match past {
        Some(past) => Tensor::cat(vec![past, new], axis),
        None => new,
    };
    newest(all, axis, keep)
}

fn newest<const D: usize>(x: Tensor<D>, axis: usize, keep: Option<usize>) -> Tensor<D> {
    let held = x.dims()[axis];
    match keep {
        Some(keep) if held > keep => {
            let mut ranges = x.dims().map(|size| 0..size);
            ranges[axis] = held - keep..held;
            x.slice(ranges)
        }
        _ => x,
    }
}

fn softmax_row(row: &[f32]) -> Vec<f32> {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = row.iter().map(|v| (v - top).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.iter().map(|v| v / sum).collect()
}

impl Drafter {
    pub(super) fn open(
        checkpoint: &mut Checkpoint,
        settings: &InklingSettings,
        spare: usize,
        body: &Device,
    ) -> Result<Option<Self>, InferError> {
        let device = match settings.draft {
            DraftPlacement::Off => return Ok(None),
            DraftPlacement::Cpu => cpu("inkling drafting on the CPU")?,
            DraftPlacement::Body => body.clone(),
        };
        let started = std::time::Instant::now();
        let config = checkpoint.config().clone();
        let mut file = checkpoint.draft_file()?;
        let draft = config.mtp_config.clone().expect("DraftFile::open checks mtp_config");
        let hold = settings.ordinary;
        let layers: Vec<DraftLayer> =
            (0..draft.num_hidden_layers).map(|layer| DraftLayer::read(&mut file, layer, hold, &device)).collect::<Result<_, _>>()?;
        let vector = |values: Vec<f32>| {
            let length = values.len();
            Tensor::<1>::from_data(TensorData::new(values, [length]), &device)
        };
        let taps = draft.target_layer_ids.len();
        let fuse = file.f32("fuse_weight")?;
        let alpha = fuse
            .chunks_exact(taps)
            .map(|row| Tensor::from_data(TensorData::new(softmax_row(row), [1, taps, 1]), &device))
            .collect();
        let markov = MarkovHead::read(&mut file, checkpoint, draft.markov_rank, hold, &device)?;
        let opened = Opened {
            seconds: started.elapsed().as_secs_f64(),
            fold_seconds: markov.fold_seconds,
            bytes: markov.bytes() + layers.iter().map(DraftLayer::bytes).sum::<usize>(),
        };
        Ok(Some(Self {
            norm: vector(file.f32("norm.weight")?),
            mask: vector(file.f32("mask_embed")?),
            markov,
            opened,
            shape: Shape::of(&draft),
            softcap: config.text_config.final_logit_softcapping,
            placement: settings.draft,
            body: body.clone(),
            config: draft,
            layers,
            alpha,
            device,
            spare,
        }))
    }

    pub(super) fn opened(&self) -> Opened {
        self.opened
    }

    pub(super) fn new_state(&self) -> DraftState {
        let layers = self.config.num_hidden_layers;
        DraftState { keys: vec![None; layers], values: vec![None; layers], f_rnn: None }
    }

    pub(super) fn captured_visits(&self) -> &[usize] {
        self.config.captured_visits()
    }

    fn here<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        match self.placement {
            DraftPlacement::Cpu => Tensor::from_data(x.into_data(), &self.device),
            _ => x,
        }
    }

    fn to_body<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        match self.placement {
            DraftPlacement::Cpu => Tensor::from_data(x.into_data(), &self.body),
            _ => x,
        }
    }

    fn mix(&self, features: Tensor<3>, row: usize, weight: &Tensor<1>) -> Tensor<2> {
        let [tokens, _, hidden] = features.dims();
        let mixed = (features * self.alpha[row].clone()).sum_dim(1).reshape([tokens, hidden]);
        norm(mixed, weight, self.config.rms_norm_eps)
    }

    pub(super) fn append(&self, state: &mut DraftState, features: Tensor<3>, first: usize) {
        let features = self.here(features);
        let [tokens, taps, hidden] = features.dims();
        let rotation = Rotation::new(first, tokens, self.shape.width, self.config.rope_theta, &self.device);
        for (layer, weights) in self.layers.iter().enumerate() {
            let mixed = self.mix(features.clone(), layer, &weights.dflare_norm);
            let (key, value) = weights.context(mixed, &rotation, &self.shape);
            let keep = self.config.is_local(layer).then_some(self.config.sliding_window_size + self.spare);
            state.keys[layer] = Some(joined(state.keys[layer].take(), key, 1, keep));
            state.values[layer] = Some(joined(state.values[layer].take(), value, 1, keep));
        }
        let newest = tokens.min(self.spare + 1);
        let last = features.slice([tokens - newest..tokens, 0..taps, 0..hidden]);
        let f_rnn = self.mix(last, self.layers.len(), &self.markov.dflare_norm);
        state.f_rnn = Some(joined(state.f_rnn.take(), f_rnn, 0, Some(self.spare + 1)));
    }

    pub(super) fn cut(&self, state: &mut DraftState, drop: usize) -> Result<(), ()> {
        for layer in 0..self.layers.len() {
            cut(&mut state.keys[layer], 1, drop)?;
            cut(&mut state.values[layer], 1, drop)?;
        }
        cut(&mut state.f_rnn, 0, drop)
    }

    pub(super) fn draft(
        &self,
        state: &DraftState,
        read: usize,
        anchor: u32,
        anchor_row: Tensor<2>,
        scores: impl FnOnce(Tensor<2>) -> Tensor<2>,
        choose: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Result<Draft, InferError> {
        let block = self.config.block_size;
        let f_rnn = state
            .f_rnn
            .clone()
            .map(|rows| newest(rows, 0, Some(1)))
            .ok_or_else(|| InferError::InvalidRequest("inkling: a draft needs at least one read token".into()))?;
        if read + block > self.config.max_position_embeddings {
            return Err(InferError::InvalidRequest("inkling: a draft would pass the head's positions".into()));
        }
        let hidden = self.config.hidden_size;
        let masks = self.mask.clone().unsqueeze::<2>().expand([block - 1, hidden]);
        let mut x = Tensor::cat(vec![self.here(anchor_row), masks], 0);
        let rotation = Rotation::new(read, block, self.shape.width, self.config.rope_theta, &self.device);
        for (layer, weights) in self.layers.iter().enumerate() {
            let window = self.config.is_local(layer).then_some(self.config.sliding_window_size);
            let seen = |x: &Option<Tensor<3>>| x.clone().map(|x| newest(x, 1, window));
            let (keys, values) = (seen(&state.keys[layer]), seen(&state.values[layer]));
            x = weights.forward(x, (keys.as_ref(), values.as_ref()), &rotation, &self.shape);
        }
        let rows = norm(x, &self.norm, self.config.rms_norm_eps).slice([1..block, 0..hidden]);
        let base = self.here(scores(self.to_body(rows.clone())));
        let (tokens, logits, states) = self.markov.run(rows.clone(), base.clone(), f_rnn, anchor, self.softcap, choose)?;
        Ok(Draft { tokens, hidden: rows, base_logits: base, logits, states })
    }
}

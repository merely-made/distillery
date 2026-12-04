// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Rejection sampling of drafted tokens, the step every loop shares
//! (inkling-body D40, D43, D48).
//!
//! A step starts once `start` tokens are generated; the newest is its anchor,
//! committed and not yet read. The drafter samples each position from its row
//! under the request's settings with the draft stream, keeping the
//! distribution `q`; the main model reads the anchor and the drafts in one
//! call. Each draft is kept with probability `min(1, p/q)` (accept stream); at
//! the first refusal the token comes from the positive part of `p - q`, and
//! after a block kept whole from `p` at the last row, both with the one value
//! the redraw stream gives per step. A step with no drafts draws its token
//! with the request's sampler at its position, as an undrafted run does. The
//! streams come from the request seed, a label and `start`, so a step redone
//! from its start chooses the same tokens (D49).

use burn::tensor::{Int, Tensor, TensorData};

use super::body::Body;
use super::rejection::{check, draw};
use super::sample::{Sampler, SplitMix64};
use crate::infer::image::Image;
use crate::infer::provider::InferError;

const DRAFT: u64 = u64::from_le_bytes(*b"draft\0\0\0");
const ACCEPT: u64 = u64::from_le_bytes(*b"accept\0\0");
const REDRAW: u64 = u64::from_le_bytes(*b"redraw\0\0");

/// The three streams of the step starting at `start` (D48).
pub(crate) struct Streams {
    pub draft: SplitMix64,
    pub accept: SplitMix64,
    pub redraw: SplitMix64,
}

impl Streams {
    pub(crate) fn new(seed: u64, start: usize) -> Self {
        let at = start as u64;
        Self {
            draft: SplitMix64::stream(seed, DRAFT, at),
            accept: SplitMix64::stream(seed, ACCEPT, at),
            redraw: SplitMix64::stream(seed, REDRAW, at),
        }
    }
}

/// What a step read before choosing: its drafts, the drafter's distribution
/// for each, and the main model's scores after the anchor and each draft.
pub(crate) struct Block {
    start: usize,
    drafts: Vec<u32>,
    q: Vec<Vec<f32>>,
    rows: Tensor<3>,
}

/// Seen by the step as it works: each scores row on the host, and the
/// numerical recovery.
pub(crate) trait Watch {
    /// A row of the main model's scores for generated position `position`.
    fn row(&mut self, _position: usize, _row: &mut Vec<f32>) {}
    /// The step is read again from its start after a non-finite row.
    fn recomputed(&mut self) {}
    /// A non-finite row after the recovery was spent.
    fn failed(&mut self) {}
}

impl Watch for () {}

/// A body's state under rejection: it holds every committed id but the
/// newest, which is the next step's anchor.
pub(crate) struct Rejecting<'a, M: Body> {
    model: &'a M,
    images: &'a [Image],
    state: M::State,
    /// The prompt, then the generated tokens.
    committed: Vec<u32>,
    prompt: usize,
}

impl<M: Body> Drop for Rejecting<'_, M> {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.committed.zeroize();
    }
}

impl<'a, M: Body> Rejecting<'a, M> {
    pub(crate) fn new(model: &'a M, images: &'a [Image], prompt: usize) -> Self {
        Self { model, images, state: model.new_state(), committed: Vec::new(), prompt }
    }

    /// Hold `ids` (the prompt, then generated tokens) and read all but the
    /// newest generated one. Returns the row after what was read: with
    /// nothing generated, the row the first token is drawn from.
    pub(crate) fn open(&mut self, ids: &[u32]) -> Result<Tensor<3>, InferError> {
        self.committed = ids.to_vec();
        self.rebuild()
    }

    /// Commit the first generated token, drawn from the prompt's row.
    pub(crate) fn first(&mut self, token: u32) {
        self.committed.push(token);
    }

    fn held(&self) -> usize {
        if self.committed.len() > self.prompt { self.committed.len() - 1 } else { self.committed.len() }
    }

    fn rebuild(&mut self) -> Result<Tensor<3>, InferError> {
        self.state = self.model.new_state();
        let ids = ids_tensor(self.model, &self.committed[..self.held()]);
        self.model.read_prompt(ids, self.images, &mut self.state)
    }

    /// Draft after the anchor with the draft stream, then read the anchor
    /// and the drafts. `room` is how many tokens the loop may still take.
    fn read(&mut self, sampler: &Sampler, start: usize, room: usize) -> Result<Block, InferError> {
        let anchor = *self.committed.last().ok_or_else(|| InferError::InvalidRequest("no anchor".into()))?;
        let mut stream = Streams::new(sampler.seed(), start).draft;
        let mut q = Vec::new();
        let mut drafts = if room > 1 {
            self.model.draft(&self.state, anchor, &mut |row| {
                let dist = sampler.probabilities(row);
                let id = draw(&dist, stream.next_f64());
                q.push(dist);
                id
            })?
        } else {
            Vec::new()
        };
        drafts.truncate(room.saturating_sub(1));
        if q.len() < drafts.len() {
            return Err(InferError::Backend("the drafter returned a token it did not choose".into()));
        }
        q.truncate(drafts.len());
        let vocab = self.model.vocab_size();
        if let Some(bad) = drafts.iter().find(|&&id| id as usize >= vocab) {
            return Err(InferError::Backend(format!("drafted token {bad} is outside the vocabulary")));
        }
        let mut ids = vec![anchor];
        ids.extend_from_slice(&drafts);
        let rows = if drafts.is_empty() {
            self.model.read(ids_tensor(self.model, &ids), &mut self.state)?
        } else {
            self.model.read_rows(ids_tensor(self.model, &ids), &mut self.state)?
        };
        if rows.dims() != [1, ids.len(), vocab] {
            return Err(InferError::Backend(format!("a read of {} ids returned scores {:?}", ids.len(), rows.dims())));
        }
        Ok(Block { start, drafts, q, rows })
    }

    /// Commit the step's `tokens` and drop the drafts read past them.
    fn settle(&mut self, tokens: &[u32]) -> Result<(), InferError> {
        self.committed.extend_from_slice(tokens);
        let keep = self.held();
        if self.model.position(&self.state) != keep && self.model.rewind(&mut self.state, keep) != keep {
            self.rebuild()?;
        }
        Ok(())
    }

    /// Choose from host rows, or ask for a read again after a non-finite one.
    fn finish(
        &mut self,
        block: &Block,
        mut rows: Vec<Vec<f32>>,
        sampler: &mut Sampler,
        recovered: &mut bool,
        watch: &mut dyn Watch,
    ) -> Result<Option<Vec<u32>>, InferError> {
        for (at, row) in rows.iter_mut().enumerate() {
            watch.row(block.start + at, row);
        }
        let bad = |row: &Vec<f32>| row.iter().any(|v| !v.is_finite());
        if !rows.iter().chain(&block.q).any(bad) {
            let tokens = decide(block, &rows, sampler);
            self.settle(&tokens)?;
            return Ok(Some(tokens));
        }
        if *recovered {
            watch.failed();
            return Err(InferError::Backend(
                "non-finite model scores after numerical recovery was already used".into(),
            ));
        }
        *recovered = true;
        watch.recomputed();
        self.rebuild()?;
        Ok(None)
    }

    /// One step from `start`: the tokens it commits, at most `room`.
    pub(crate) fn step(
        &mut self,
        sampler: &mut Sampler,
        start: usize,
        room: usize,
        recovered: &mut bool,
        watch: &mut dyn Watch,
    ) -> Result<Vec<u32>, InferError> {
        loop {
            let block = self.read(sampler, start, room)?;
            let rows = host_rows(block.rows.clone())?;
            if let Some(tokens) = self.finish(&block, rows, sampler, recovered, watch)? {
                return Ok(tokens);
            }
        }
    }

    /// [`Self::step`] with the scores read back asynchronously.
    pub(crate) async fn step_async(
        &mut self,
        sampler: &mut Sampler,
        start: usize,
        room: usize,
        recovered: &mut bool,
    ) -> Result<Vec<u32>, InferError> {
        loop {
            let block = self.read(sampler, start, room)?;
            let rows = host_rows_async(block.rows.clone()).await?;
            if let Some(tokens) = self.finish(&block, rows, sampler, recovered, &mut ())? {
                return Ok(tokens);
            }
        }
    }
}

/// The step's tokens from the main model's finite score rows.
fn decide(block: &Block, rows: &[Vec<f32>], sampler: &mut Sampler) -> Vec<u32> {
    if block.drafts.is_empty() {
        sampler.position(block.start as u64);
        return vec![sampler.sample(&rows[0])];
    }
    let Streams { mut accept, mut redraw, .. } = Streams::new(sampler.seed(), block.start);
    let resample = redraw.next_f64();
    let mut out = Vec::with_capacity(block.drafts.len() + 1);
    for (at, &draft) in block.drafts.iter().enumerate() {
        let p = sampler.probabilities(&rows[at]);
        let (token, kept) = check(&p, &block.q[at], draft, accept.next_f64(), resample);
        out.push(token);
        if !kept {
            return out;
        }
    }
    out.push(draw(&sampler.probabilities(&rows[block.drafts.len()]), resample));
    out
}

/// The first generated token, drawn from the prompt's row as an undrafted
/// run draws it.
pub(crate) fn first_token(sampler: &mut Sampler, rows: &[Vec<f32>]) -> u32 {
    sampler.position(0);
    sampler.sample(rows.last().expect("a scores row"))
}

pub(crate) fn host_rows(rows: Tensor<3>) -> Result<Vec<Vec<f32>>, InferError> {
    let vocab = rows.dims()[2];
    let flat = rows.into_data().try_to_vec::<f32>().map_err(|e| InferError::Backend(format!("read scores: {e}")))?;
    Ok(flat.chunks(vocab).map(<[f32]>::to_vec).collect())
}

async fn host_rows_async(rows: Tensor<3>) -> Result<Vec<Vec<f32>>, InferError> {
    let vocab = rows.dims()[2];
    let data = rows.into_data_async().await.map_err(|e| InferError::Backend(format!("read scores: {e}")))?;
    let flat = data.try_to_vec::<f32>().map_err(|e| InferError::Backend(format!("decode scores: {e}")))?;
    Ok(flat.chunks(vocab).map(<[f32]>::to_vec).collect())
}

fn ids_tensor<M: Body>(model: &M, ids: &[u32]) -> Tensor<2, Int> {
    let data: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
    Tensor::from_data(TensorData::new(data, [1, ids.len()]), &model.device())
}

/// The plain loop under rejection: generated ids, eos excluded; `on_token`
/// sees each and may stop after it.
pub(crate) fn generate<M: Body>(
    model: &M,
    prompt_ids: &[u32],
    max_new: usize,
    eos: &[u32],
    images: &[Image],
    sampler: &mut Sampler,
    on_token: &mut dyn FnMut(u32) -> std::ops::ControlFlow<()>,
) -> Result<Vec<u32>, InferError> {
    if max_new == 0 {
        return Ok(Vec::new());
    }
    let mut reader = Rejecting::new(model, images, prompt_ids.len());
    let mut tokens = vec![first_token(sampler, &host_rows(reader.open(prompt_ids)?)?)];
    reader.first(tokens[0]);
    let (mut out, mut recovered) = (Vec::new(), false);
    loop {
        for token in tokens {
            if eos.contains(&token) {
                return Ok(out);
            }
            out.push(token);
            if on_token(token).is_break() || out.len() == max_new {
                return Ok(out);
            }
        }
        tokens = reader.step(sampler, out.len(), max_new - out.len(), &mut recovered, &mut ())?;
    }
}

/// The async loop under rejection; `should_cancel` is asked before each token
/// crosses to the observer. Returns the ids and whether it was cancelled.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn generate_async<M: Body>(
    model: &M,
    prompt_ids: &[u32],
    max_new: usize,
    eos: &[u32],
    images: &[Image],
    sampler: &mut Sampler,
    should_cancel: &mut dyn FnMut() -> bool,
    on_token: &mut dyn FnMut(u32) -> std::ops::ControlFlow<()>,
) -> Result<(Vec<u32>, bool), InferError> {
    if max_new == 0 {
        return Ok((Vec::new(), false));
    }
    let mut reader = Rejecting::new(model, images, prompt_ids.len());
    let prompt = reader.open(prompt_ids)?;
    let mut tokens = vec![first_token(sampler, &host_rows_async(prompt).await?)];
    reader.first(tokens[0]);
    let (mut out, mut recovered) = (Vec::new(), false);
    loop {
        for token in tokens {
            if should_cancel() {
                return Ok((out, true));
            }
            if eos.contains(&token) {
                return Ok((out, false));
            }
            out.push(token);
            if on_token(token).is_break() || out.len() == max_new {
                return Ok((out, false));
            }
        }
        tokens = reader.step_async(sampler, out.len(), max_new - out.len(), &mut recovered).await?;
    }
}

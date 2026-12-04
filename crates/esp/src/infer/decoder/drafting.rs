// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The drafting step every generation loop shares (inkling-body D42, D43).
//!
//! A loop chooses a token from a scores row exactly as it would without
//! drafting, then hands the committed tokens to [`Reader::advance`] for the
//! next row. With drafting on, the reader asks the body for drafts after the
//! token, reads the token and its drafts in one call, and keeps the row after
//! each draft. While the loop's next choices equal the drafts, their rows are
//! already read; at the first difference the reader rewinds the state past
//! the drafts it dropped and reads on. Token choice, sampler draws, callbacks,
//! stop handling and checkpoints stay in the loop, so under exact match a
//! drafted run commits what an undrafted one does, with fewer reads.

use std::collections::VecDeque;

use burn::tensor::{Int, Tensor, TensorData};

use super::body::Body;
use super::provider::DecoderProvider;
use crate::infer::image::Image;
use crate::infer::provider::{Acceptance, GenerationRequest, InferError};

impl<M: Body> DecoderProvider<M> {
    /// The acceptance rule for a request that names none (inkling-body D46);
    /// exact match unless set (D40). On a body that cannot draft, a default of
    /// exact or rejection runs as off and the record names off; a request
    /// that itself names exact or rejection there is refused.
    pub fn with_acceptance(mut self, rule: Acceptance) -> Self {
        self.acceptance = rule;
        self
    }

    /// The provider's default acceptance rule.
    pub fn acceptance(&self) -> Acceptance {
        self.acceptance
    }

    /// The rule `request` runs under: its own, or the provider's default.
    pub(super) fn rule_for(&self, request: &GenerationRequest) -> Result<Acceptance, InferError> {
        rule_for(self.model.drafts(), self.acceptance, request)
    }
}

/// The rule a run uses, as the record names it. A constrained or greedy run
/// under rejection is checked by exact match (D45; rejection at temperature
/// zero is exact match).
///
/// # Errors
/// A request naming exact or rejection on a body that cannot draft; a
/// sampled, unconstrained run under rejection, whose step is not wired yet.
pub(crate) fn rule_for(
    drafts: bool,
    default: Acceptance,
    request: &GenerationRequest,
) -> Result<Acceptance, InferError> {
    let rule = match request.acceptance {
        Some(rule) if rule != Acceptance::Off && !drafts => {
            return Err(InferError::Unsupported {
                feature: "drafting".into(),
                detail: format!("the request asks for {rule:?} acceptance and this body's drafter is off"),
            });
        },
        Some(rule) => rule,
        None if !drafts => Acceptance::Off,
        None => default,
    };
    if rule == Acceptance::Rejection && (request.output_grammar.is_some() || request.temperature == 0.0) {
        return Ok(Acceptance::Exact);
    }
    if rule == Acceptance::Rejection {
        return Err(rejection_unwired());
    }
    Ok(rule)
}

/// Refusal of a sampled run under rejection until its step is wired.
pub(crate) fn rejection_unwired() -> InferError {
    InferError::Unsupported {
        feature: "rejection acceptance".into(),
        detail: "rejection sampling of drafted tokens is not wired into the generation loop yet".into(),
    }
}

/// Refuse resuming a record made under `recorded` with `rule` (D44).
///
/// # Errors
/// When the two could commit different tokens.
pub(crate) fn check_replay(recorded: Acceptance, rule: Acceptance) -> Result<(), InferError> {
    if recorded.replays_as(rule) {
        return Ok(());
    }
    Err(InferError::InvalidRequest(format!(
        "the checkpoint was made under {recorded:?} acceptance and this run would use {rule:?}"
    )))
}

/// A body's state with the committed ids it holds and the drafts read past
/// them.
pub(crate) struct Reader<'a, M: Body> {
    model: &'a M,
    images: &'a [Image],
    drafting: bool,
    state: M::State,
    /// The prompt, then every token handed to [`Self::advance`].
    committed: Vec<u32>,
    /// Drafts read past `committed`, each with the row after it.
    ahead: VecDeque<(u32, Tensor<3>)>,
}

impl<M: Body> Drop for Reader<'_, M> {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.committed.zeroize();
    }
}

impl<'a, M: Body> Reader<'a, M> {
    /// Drafting runs when the rule is not off and the body can draft.
    pub(crate) fn new(model: &'a M, images: &'a [Image], rule: Acceptance) -> Self {
        Self {
            model,
            images,
            drafting: rule != Acceptance::Off && model.drafts(),
            state: model.new_state(),
            committed: Vec::new(),
            ahead: VecDeque::new(),
        }
    }

    /// Read a prompt (or a resumed prefix) into a fresh state; the row after it.
    pub(crate) fn prompt(&mut self, ids: &[u32]) -> Result<Tensor<3>, InferError> {
        self.committed = ids.to_vec();
        self.restart()
    }

    /// Read every committed id again into a fresh state, dropping any drafts:
    /// the numerical recovery's recompute.
    pub(crate) fn restart(&mut self) -> Result<Tensor<3>, InferError> {
        self.ahead.clear();
        self.state = self.model.new_state();
        let ids = ids_tensor(self.model, &self.committed);
        self.model.read_prompt(ids, self.images, &mut self.state)
    }

    /// Commit `tokens` and return the row after the last. `room` is how many
    /// more tokens the loop may still choose; drafts past that are not read.
    pub(crate) fn advance(&mut self, tokens: &[u32], room: usize) -> Result<Tensor<3>, InferError> {
        for (at, &token) in tokens.iter().enumerate() {
            if self.ahead.front().is_none_or(|(draft, _)| *draft != token) {
                return self.read_fresh(&tokens[at..], room);
            }
            let (_, row) = self.ahead.pop_front().expect("a matching draft");
            self.committed.push(token);
            if at + 1 == tokens.len() {
                return Ok(row);
            }
        }
        Err(InferError::InvalidRequest("no token to read".into()))
    }

    /// Drop the drafts ahead, then read `rest`, drafting after a single token.
    fn read_fresh(&mut self, rest: &[u32], room: usize) -> Result<Tensor<3>, InferError> {
        if !self.ahead.is_empty() {
            self.ahead.clear();
            let keep = self.committed.len();
            if self.model.rewind(&mut self.state, keep) != keep {
                self.restart()?;
            }
        }
        self.committed.extend_from_slice(rest);
        let mut drafts = match rest {
            [anchor] if self.drafting && room > 1 => self.model.draft(&self.state, *anchor, &mut argmax)?,
            _ => Vec::new(),
        };
        drafts.truncate(room.saturating_sub(1));
        if drafts.is_empty() {
            return self.model.read(ids_tensor(self.model, rest), &mut self.state);
        }
        let vocab = self.model.vocab_size();
        if let Some(bad) = drafts.iter().find(|&&id| id as usize >= vocab) {
            return Err(InferError::Backend(format!("drafted token {bad} is outside the vocabulary")));
        }
        let mut ids = rest.to_vec();
        ids.extend_from_slice(&drafts);
        let rows = self.model.read_rows(ids_tensor(self.model, &ids), &mut self.state)?;
        if rows.dims() != [1, ids.len(), vocab] {
            return Err(InferError::Backend(format!(
                "a read of {} ids returned scores {:?}",
                ids.len(),
                rows.dims()
            )));
        }
        let row = |at: usize| rows.clone().slice([0..1, at..at + 1, 0..vocab]);
        self.ahead = drafts.iter().enumerate().map(|(at, &id)| (id, row(at + 1))).collect();
        Ok(row(0))
    }
}

/// The drafter's choice under exact match: the highest score, the lowest id
/// on a tie.
pub(crate) fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map_or(0, |(id, _)| id as u32)
}

fn ids_tensor<M: Body>(model: &M, ids: &[u32]) -> Tensor<2, Int> {
    let data: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
    Tensor::from_data(TensorData::new(data, [1, ids.len()]), &model.device())
}

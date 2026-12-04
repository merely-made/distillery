// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The Inkling body's side of the shared drafting step (inkling-body D42,
//! P5): drafts from the prediction head, a scores row for every position of
//! one read, and counters tests read to work out what drafting bought.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use burn::tensor::{Int, Tensor};

use super::super::draft::Opened;
use super::{InklingModel, InklingState};
use crate::infer::InferError;
use crate::infer::decoder::body::Body;

/// What the body has done since it was made or last reset. Times are wall
/// time inside the calls; on a GPU a read's time leaves out device work that
/// is still queued when it returns, while a draft reads its scores back.
#[doc(hidden)]
#[derive(Default, Debug)]
pub struct Counters {
    reads: AtomicUsize,
    rows: AtomicUsize,
    drafts: AtomicUsize,
    drafted: AtomicUsize,
    read_nanos: AtomicU64,
    draft_nanos: AtomicU64,
}

/// A copy of [`Counters`] at one moment.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Calls that read tokens into a state (prompts, single tokens, rows).
    pub reads: usize,
    /// Tokens those calls read.
    pub rows: usize,
    /// Drafts made.
    pub drafts: usize,
    /// Tokens those drafts proposed.
    pub drafted: usize,
    pub read_nanos: u64,
    pub draft_nanos: u64,
}

impl Counts {
    /// `self` less `earlier`.
    pub fn since(&self, earlier: &Counts) -> Counts {
        Counts {
            reads: self.reads - earlier.reads,
            rows: self.rows - earlier.rows,
            drafts: self.drafts - earlier.drafts,
            drafted: self.drafted - earlier.drafted,
            read_nanos: self.read_nanos - earlier.read_nanos,
            draft_nanos: self.draft_nanos - earlier.draft_nanos,
        }
    }
}

impl Counters {
    pub fn counts(&self) -> Counts {
        Counts {
            reads: self.reads.load(Relaxed),
            rows: self.rows.load(Relaxed),
            drafts: self.drafts.load(Relaxed),
            drafted: self.drafted.load(Relaxed),
            read_nanos: self.read_nanos.load(Relaxed),
            draft_nanos: self.draft_nanos.load(Relaxed),
        }
    }
}

/// Adds a read's time when it ends, however it ends.
pub(super) struct Timed<'a> {
    nanos: &'a AtomicU64,
    started: Instant,
}

impl Drop for Timed<'_> {
    fn drop(&mut self) {
        self.nanos.fetch_add(self.started.elapsed().as_nanos() as u64, Relaxed);
    }
}

impl InklingModel {
    /// The body's counters, shared: keep the handle before the model moves
    /// into a provider.
    #[doc(hidden)]
    pub fn counters(&self) -> Arc<Counters> {
        Arc::clone(&self.counters)
    }

    /// What opening the prediction head cost, when it is placed.
    #[doc(hidden)]
    pub fn head_opened(&self) -> Option<Opened> {
        self.drafter.as_ref().map(|drafter| drafter.opened())
    }

    /// Count one read of `tokens` and time it until the guard drops.
    pub(super) fn count_read(&self, tokens: usize) -> Timed<'_> {
        self.counters.reads.fetch_add(1, Relaxed);
        self.counters.rows.fetch_add(tokens, Relaxed);
        Timed { nanos: &self.counters.read_nanos, started: Instant::now() }
    }

    /// [`Body::read_rows`](crate::infer::decoder::Body::read_rows) in one
    /// pass: every position's scores, `[1, tokens, vocab]`.
    pub(super) fn read_all_rows(&self, ids: Tensor<2, Int>, state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        let [rows, tokens] = ids.dims();
        if rows != 1 || tokens == 0 {
            return Err(InferError::InvalidRequest(format!("inkling: a read of {rows} by {tokens} ids")));
        }
        let read = self.read_row(self.embed_row(ids.reshape([tokens])), state)?;
        Ok(self.scores(read).reshape([1, tokens, self.vocab_size()]))
    }

    /// [`Body::draft`](crate::infer::decoder::Body::draft): no tokens when the
    /// head is off, nothing is read yet, or the block would pass the head's
    /// positions (the loop then reads one token at a time).
    pub(super) fn step_draft(
        &self,
        state: &InklingState,
        anchor: u32,
        choose: &mut dyn FnMut(&[f32]) -> u32,
    ) -> Result<Vec<u32>, InferError> {
        let Some(head) = self.config.mtp_config.as_ref() else { return Ok(Vec::new()) };
        if self.drafter.is_none() || state.position == 0 || state.position + head.block_size > head.max_position_embeddings {
            return Ok(Vec::new());
        }
        let started = Instant::now();
        let tokens = self.draft_with(state, anchor, choose)?;
        self.counters.draft_nanos.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        self.counters.drafts.fetch_add(1, Relaxed);
        self.counters.drafted.fetch_add(tokens.len(), Relaxed);
        Ok(tokens)
    }
}

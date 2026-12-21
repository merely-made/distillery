use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use burn::tensor::{Int, Tensor};

use super::super::draft::Opened;
use super::{InklingModel, InklingState};
use crate::infer::InferError;
use crate::infer::decoder::body::Body;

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

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub reads: usize,
    pub rows: usize,
    pub drafts: usize,
    pub drafted: usize,
    pub read_nanos: u64,
    pub draft_nanos: u64,
}

impl Counts {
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
    #[doc(hidden)]
    pub fn counters(&self) -> Arc<Counters> {
        Arc::clone(&self.counters)
    }

    #[doc(hidden)]
    pub fn head_opened(&self) -> Option<Opened> {
        self.drafter.as_ref().map(|drafter| drafter.opened())
    }

    pub(super) fn count_read(&self, tokens: usize) -> Timed<'_> {
        self.counters.reads.fetch_add(1, Relaxed);
        self.counters.rows.fetch_add(tokens, Relaxed);
        Timed { nanos: &self.counters.read_nanos, started: Instant::now() }
    }

    pub(super) fn read_all_rows(&self, ids: Tensor<2, Int>, state: &mut InklingState) -> Result<Tensor<3>, InferError> {
        let [rows, tokens] = ids.dims();
        if rows != 1 || tokens == 0 {
            return Err(InferError::InvalidRequest(format!("inkling: a read of {rows} by {tokens} ids")));
        }
        let read = self.read_row(self.embed_row(ids.reshape([tokens])), state)?;
        Ok(self.scores(read).reshape([1, tokens, self.vocab_size()]))
    }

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

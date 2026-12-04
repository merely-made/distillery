// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The provider's durable loop under rejection sampling (inkling-body D48,
//! D49). Each committed token, and a terminating eos, takes one sampling
//! position, as under exact match, so `draws` equals the committed count and
//! the resume check is unchanged. While a step's tokens are being committed
//! the checkpoint names where the step began; a resume rebuilds the state
//! there, redoes the step from the same streams, refuses unless it gives the
//! tokens already committed, and commits the rest.

use std::sync::atomic::Ordering::Relaxed;

use super::body::Body;
use super::provider::{DecoderProvider, StreamObserver};
use super::rejection_step::{Rejecting, Watch, first_token, host_rows};
use super::sample::Sampler;
use crate::infer::provider::{Acceptance, GenerationCheckpoint, GenerationRequest, InferError};

/// Refuse a step start that cannot be: under another rule, on a finished run,
/// or outside the committed tokens.
pub(super) fn check_step(cp: &GenerationCheckpoint, rule: Acceptance) -> Result<(), InferError> {
    match cp.step_start {
        Some(start) if rule != Acceptance::Rejection || cp.complete || start == 0 || start >= cp.token_ids.len() => {
            Err(InferError::InvalidRequest("invalid rejection step start in the checkpoint".into()))
        },
        _ => Ok(()),
    }
}

/// The provider's score counters and test faults, seen from a step.
struct Watched<'p, M: Body>(&'p DecoderProvider<M>);

impl<M: Body> Watch for Watched<'_, M> {
    fn row(&mut self, position: usize, row: &mut Vec<f32>) {
        #[cfg(test)]
        if let Some(fault) = self.0.score_faults.lock().unwrap().remove(&position) {
            *row = fault;
        }
        let _ = position;
        self.0.score_counters.observe(row);
    }

    fn recomputed(&mut self) {
        self.0.score_counters.prefix_recomputations.fetch_add(1, Relaxed);
        tracing::warn!("non-finite decoder scores in a rejection step; reading the step again from its start");
    }

    fn failed(&mut self) {
        self.0.score_counters.failed_recoveries.fetch_add(1, Relaxed);
    }
}

impl<M: Body> DecoderProvider<M> {
    /// Continue `cp` under rejection. `prefix` is the prompt then the
    /// committed tokens; `observer` has seen them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_rejecting(
        &self,
        request: &GenerationRequest,
        mut cp: GenerationCheckpoint,
        prefix: &[u32],
        max_new: usize,
        sampler: &mut Sampler,
        observer: &mut StreamObserver<'_, M>,
        commit: &mut dyn FnMut(&GenerationCheckpoint) -> Result<(), InferError>,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<GenerationCheckpoint, InferError> {
        let generated = cp.token_ids.len();
        let prompt = prefix.len() - generated;
        let mut reader = Rejecting::new(&self.model, &request.images, prompt);
        let (mut watch, mut recovered) = (Watched(self), false);
        let (mut start, mut tokens) = match cp.step_start {
            Some(start) => {
                reader.open(&prefix[..prompt + start])?;
                let redone = reader.step(sampler, start, max_new - start, &mut recovered, &mut watch)?;
                let done = generated - start;
                if redone.len() <= done || redone[..done] != cp.token_ids[start..] {
                    return Err(InferError::InvalidRequest(
                        "the redone rejection step does not give the committed tokens".into(),
                    ));
                }
                (start, redone[done..].to_vec())
            },
            None if generated == 0 => {
                let token = first_token(sampler, &host_rows(reader.open(prefix)?)?);
                reader.first(token);
                (0, vec![token])
            },
            None => {
                reader.open(prefix)?;
                (generated, reader.step(sampler, generated, max_new - generated, &mut recovered, &mut watch)?)
            },
        };
        loop {
            let last = tokens.len();
            for (at, token) in tokens.into_iter().enumerate() {
                if stop() {
                    return Ok(cp);
                }
                cp.draws += 1;
                if self.eos_token_ids.contains(&token) {
                    cp.complete = true;
                } else {
                    cp.token_ids.push(token);
                    let _ = observer.observe(token);
                    if let Some(error) = observer.decode_error.take() {
                        return Err(error);
                    }
                    cp.complete = observer.stopped_by_string || cp.token_ids.len() == max_new;
                }
                cp.step_start = (at + 1 < last && !cp.complete).then_some(start);
                cp.text = observer.emitted.clone();
                if cp.complete && !observer.stopped_by_string {
                    cp.text = self.decode(&cp.token_ids)?;
                }
                commit(&cp)?;
                if cp.complete || stop() {
                    return Ok(cp);
                }
            }
            start = cp.token_ids.len();
            tokens = reader.step(sampler, start, max_new - start, &mut recovered, &mut watch)?;
        }
    }
}

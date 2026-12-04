// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Dropping the newest positions from a state. Every tensor a state keeps
//! ends at its newest position, and whatever keeps only the last few keeps
//! `spare` more, so dropping up to `spare` positions is cutting rows off the
//! end of each: a full layer's keys and values, a sliding layer's (still
//! `window - 1` behind the new end), each convolution's inputs (still
//! `taps - 1`), and the head's context and Markov rows.

use super::super::ops::cut;
use super::{InklingModel, InklingState};

impl InklingModel {
    /// Newest positions [`Body::rewind`](crate::infer::decoder::Body::rewind)
    /// drops exactly ([`InklingSettings::rewind_depth`](crate::infer::inkling::InklingSettings::rewind_depth)).
    pub fn rewind_depth(&self) -> usize {
        self.spare
    }

    pub(super) fn rewind_state(&self, state: &mut InklingState, position: usize) -> usize {
        let end = state.position;
        if position >= end {
            return end;
        }
        let drop = end - position;
        // Staged layers cut first; if they cannot, the run starts over.
        if position > 0 && drop <= self.spare && self.cut_stages(state, position).is_ok() && self.cut_state(state, drop).is_ok() {
            state.position = position;
            return position;
        }
        *state = crate::infer::decoder::Body::new_state(self);
        0
    }

    fn cut_state(&self, state: &mut InklingState, drop: usize) -> Result<(), ()> {
        for slot in &mut state.slots {
            cut(&mut slot.keys, 1, drop)?;
            cut(&mut slot.values, 1, drop)?;
            for tail in &mut slot.tails {
                cut(tail, 0, drop)?;
            }
        }
        match (&self.drafter, &mut state.draft) {
            (Some(drafter), Some(draft)) => drafter.cut(draft, drop),
            _ => Ok(()),
        }
    }
}

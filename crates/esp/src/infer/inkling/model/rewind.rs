use super::super::ops::cut;
use super::{InklingModel, InklingState};

impl InklingModel {
    pub fn rewind_depth(&self) -> usize {
        self.spare
    }

    pub(super) fn rewind_state(&self, state: &mut InklingState, position: usize) -> usize {
        let end = state.position;
        if position >= end {
            return end;
        }
        let drop = end - position;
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

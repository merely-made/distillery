// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The separation contract: what a host holds once a model is loaded, whichever
//! architecture it is.

use super::StereoBuffer;
use crate::audio::Cancelled;

/// Why [`SeparationModel::separate`] produced no stems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SeparateError {
    /// The buffer's rate is not the model's. Nothing was computed.
    #[error("sample rate mismatch: the model runs at {expected} Hz, the buffer says {got} Hz")]
    SampleRate { expected: u32, got: u32 },
    /// The caller's `cancel` answered true.
    #[error("separation cancelled")]
    Cancelled,
}

impl From<Cancelled> for SeparateError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// A separation model ready to run: stereo audio in, one stereo buffer out for every
/// stem the model knows.
///
/// [`load`](super::load) hands one back boxed, so a host keeps a single type whatever
/// the architecture. The model never resamples: the caller converts the audio to
/// [`Self::sample_rate`] first, and converts the stems afterwards if it wants another
/// rate. `Send` is a supertrait so that a model loaded in one place can be handed to
/// the thread that runs it.
pub trait SeparationModel: Send {
    /// The one rate this model accepts, in Hz. [`Self::separate`] refuses a buffer
    /// that claims any other.
    fn sample_rate(&self) -> u32;

    /// A label for each buffer [`Self::separate`] returns: the i-th name belongs to
    /// the i-th buffer. The names are the ones in the model's own files, unchanged.
    /// Match stems by name; architectures disagree on the order.
    fn stem_names(&self) -> &[String];

    /// The architecture's own run, without the checks. For implementers: `input` is
    /// already known to be at [`Self::sample_rate`] and to hold at least one frame.
    /// Hosts call [`Self::separate`].
    ///
    /// # Errors
    ///
    /// [`Cancelled`] once `cancel` answers true.
    fn separate_at_model_rate(
        &self,
        input: &StereoBuffer,
        progress: &dyn Fn(f32),
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<StereoBuffer>, Cancelled>;

    /// Splits a whole recording into `stem_names().len()` buffers, each with as many
    /// frames as `input` and at the model's rate.
    ///
    /// `progress` is called with the share of the work finished; it never goes down,
    /// and the last call of a successful run carries 1.0. `cancel` is asked before
    /// each piece of work (a chunk or a segment); after it answers true no further
    /// piece starts. A buffer with no frames is not an error: it gives buffers with
    /// no frames and a single `progress(1.0)`.
    ///
    /// Implementations keep this method as provided and write
    /// [`Self::separate_at_model_rate`].
    ///
    /// # Errors
    ///
    /// [`SeparateError::SampleRate`], before any work, when `input.sample_rate` is not
    /// [`Self::sample_rate`]. [`SeparateError::Cancelled`] once `cancel` answers true.
    fn separate(
        &self,
        input: &StereoBuffer,
        progress: &dyn Fn(f32),
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<StereoBuffer>, SeparateError> {
        let expected = self.sample_rate();
        if input.sample_rate != expected {
            return Err(SeparateError::SampleRate {
                expected,
                got: input.sample_rate,
            });
        }
        if input.frames() == 0 {
            progress(1.0);
            let empty = StereoBuffer::new(expected, Vec::new());
            return Ok(vec![empty; self.stem_names().len()]);
        }
        Ok(self.separate_at_model_rate(input, progress, cancel)?)
    }
}

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Resuming a run that has images (inkling-body D25, D32, D37). The journal
//! keeps each image as size and hash, so a run read back from it holds no
//! pixels. The caller hands them in here; they are checked against the record
//! and ride only in the request sent to the actor, never in the run table or
//! the journal.

use esp::infer::{GenerationRequest, Image};

use super::{InferenceLane, InferenceLaneError, RunRecord};

/// Whether the run's images lack pixels (the run was read from a journal).
pub(super) fn needs_images(record: &RunRecord) -> bool {
    record.request.images.iter().any(|image| !image.has_pixels())
}

/// The request to send with `images` filled in, or `None` when the run needs
/// none and none were given.
///
/// # Errors
/// When `images` are not the run's recorded images, in count, order, size,
/// format or hash.
pub(super) fn supplied_request(
    record: &RunRecord,
    images: &[Image],
) -> Result<Option<GenerationRequest>, InferenceLaneError> {
    if images.is_empty() && !needs_images(record) {
        return Ok(None);
    }
    let mut request = record.request.clone();
    request
        .supply_images(images)
        .map_err(|error| InferenceLaneError::Images(error.to_string()))?;
    Ok(Some(request))
}

impl InferenceLane {
    /// Continue a paused run that has images, with the caller's pixels.
    ///
    /// `images` must match the run's recorded images in count, order, width,
    /// height, format and hash. A mismatch is refused and the run stays paused,
    /// so it can be resumed later with the right images. The pixels reach only
    /// the request sent to the provider; the run table and journal keep size
    /// and hash. A run without images resumes with [`Self::resume`].
    pub fn resume_with_images(
        &self,
        run: &str,
        reason: &str,
        images: &[Image],
    ) -> Result<(), InferenceLaneError> {
        self.resume_run(run, reason, images)
    }
}

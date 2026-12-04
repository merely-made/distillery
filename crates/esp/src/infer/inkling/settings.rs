// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What a caller chooses about how the model is held.

use super::draft::DraftPlacement;
use super::experts::ExpertHold;
use super::held::OrdinaryHold;
use super::vision_hold::{DEFAULT_MAX_IMAGE_TOKENS, DEFAULT_VISION_SCORE_BYTES, VisionLoad, VisionPlacement};

#[derive(Clone, Debug)]
pub struct InklingSettings {
    /// Bytes of experts kept in memory at once, counted as each is held
    /// (decoded f32, NVFP4 or MXFP8 as the layer and `experts` say). An expert
    /// that is not held is read from the checkpoint when a token is routed to
    /// it.
    pub expert_cache_bytes: usize,
    /// Bytes of built experts (the packed bytes of an as-stored layer) kept in
    /// host memory beyond the device's; a device miss the host holds is only
    /// an upload. Least recently used go first; 0 turns the tier off. Experts
    /// held decoded do not use it.
    pub expert_host_cache_bytes: usize,
    /// How the weights other than experts and the input embedding are held.
    pub ordinary: OrdinaryHold,
    /// How the routed experts are held.
    pub experts: ExpertHold,
    /// Where the vision encoder runs, if at all (always in f32).
    pub vision: VisionPlacement,
    /// When the vision encoder's weights are read.
    pub vision_load: VisionLoad,
    /// The most image tokens one image may take; an image over it is refused,
    /// never resized.
    pub max_image_tokens: usize,
    /// Bytes of attention scores the vision encoder holds at once; a smaller
    /// number is slower and uses less memory.
    pub vision_score_bytes: usize,
    /// Where the prediction head runs, if at all (always in f32, weights held
    /// as `ordinary` says). Off keeps no state for it and reads no file.
    pub draft: DraftPlacement,
    /// How many of the newest positions a rewind can drop exactly; a rewind
    /// further back starts over. Each costs every state one more row of each
    /// convolution's history and of each windowed layer's keys and values.
    /// `None` is the head's `block_size` (one checked draft), or 0 when the
    /// config has no head.
    pub rewind_depth: Option<usize>,
}

impl InklingSettings {
    /// The settings for a GPU: half-float ordinary weights widened at use,
    /// experts as stored, `expert_cache_bytes` of them on the device and
    /// `expert_host_cache_bytes` more in host memory. The vision encoder runs
    /// on the CPU and its rows move to the GPU.
    pub fn gpu(expert_cache_bytes: usize, expert_host_cache_bytes: usize) -> Self {
        Self {
            expert_cache_bytes,
            expert_host_cache_bytes,
            ordinary: OrdinaryHold::Half,
            experts: ExpertHold::AsStored,
            ..Self::default()
        }
    }
}

/// The CPU values: f32 throughout, experts decoded, 4 GiB of them held, no
/// host tier. The vision encoder is on the CPU (which is the body's device
/// here), read on the first image and kept. The prediction head is off; a
/// rewind reaches back one draft block.
impl Default for InklingSettings {
    fn default() -> Self {
        Self {
            expert_cache_bytes: 4 << 30,
            expert_host_cache_bytes: 0,
            ordinary: OrdinaryHold::F32,
            experts: ExpertHold::Decoded,
            vision: VisionPlacement::Cpu,
            vision_load: VisionLoad::OnFirstImage,
            max_image_tokens: DEFAULT_MAX_IMAGE_TOKENS,
            vision_score_bytes: DEFAULT_VISION_SCORE_BYTES,
            draft: DraftPlacement::Off,
            rewind_depth: None,
        }
    }
}

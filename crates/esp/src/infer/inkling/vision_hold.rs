// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! How the model holds its vision encoder: where it runs (inkling-body D26),
//! when its weights are read (D31), and the most image tokens one image may
//! take (D27).

use std::sync::{Arc, Mutex};

use burn::tensor::{Device, Tensor};

use super::experts::Experts;
use super::image::Image;
use super::vision::VisionEncoder;
use super::{InklingConfig, InklingSettings};
use crate::infer::InferError;

/// Where the vision encoder runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionPlacement {
    /// Not at all: a request with an image is refused.
    Off,
    /// On the CPU backend (needs feature `decoder-flex`); its rows are moved
    /// to the body's device.
    Cpu,
    /// On the body's device.
    Body,
}

/// When the vision encoder's weights are read from the checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionLoad {
    /// When the model is opened, and kept.
    AtOpen,
    /// When the first image arrives, and kept.
    OnFirstImage,
    /// For each call that has images, then dropped.
    EveryImage,
}

/// The default most image tokens one image may take. A placeholder: the owner
/// sets it from measurements (D27).
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 1024;

/// The default bytes of attention scores the encoder holds at once.
pub const DEFAULT_VISION_SCORE_BYTES: usize = 64 << 20;

pub(super) struct Vision {
    placement: VisionPlacement,
    load: VisionLoad,
    max_tokens: usize,
    score_bytes: usize,
    block: usize,
    body: Device,
    encoder: Mutex<Option<Arc<VisionEncoder>>>,
}

/// The CPU backend, or an error naming `feature` when this build has none.
pub(super) fn cpu(feature: &str) -> Result<Device, InferError> {
    #[cfg(feature = "decoder-flex")]
    {
        let _ = feature;
        Ok(Device::flex())
    }
    #[cfg(not(feature = "decoder-flex"))]
    {
        Err(InferError::Unsupported {
            feature: feature.into(),
            detail: "this build has no CPU backend (feature decoder-flex)".into(),
        })
    }
}

impl Vision {
    pub(super) fn new(settings: &InklingSettings, config: &InklingConfig, body: &Device) -> Self {
        Self {
            placement: settings.vision,
            load: settings.vision_load,
            max_tokens: settings.max_image_tokens,
            score_bytes: settings.vision_score_bytes,
            block: config.vision_config.block_size(),
            body: body.clone(),
            encoder: Mutex::new(None),
        }
    }

    /// Image tokens `image` takes, or an error naming the limit it is over.
    pub(super) fn tokens(&self, image: &Image) -> Result<usize, InferError> {
        let tokens = image.tokens(self.block);
        if tokens > self.max_tokens {
            return Err(InferError::InvalidRequest(format!(
                "inkling: a {} by {} image takes {tokens} image tokens, over the limit of {} \
                 (InklingSettings::max_image_tokens); images are never resized",
                image.width(),
                image.height(),
                self.max_tokens
            )));
        }
        Ok(tokens)
    }

    fn encoder(&self, experts: &Experts) -> Result<Arc<VisionEncoder>, InferError> {
        let mut held = self
            .encoder
            .lock()
            .map_err(|_| InferError::Backend("inkling: the vision lock was poisoned".into()))?;
        if let Some(encoder) = held.as_ref() {
            return Ok(encoder.clone());
        }
        let device = match self.placement {
            VisionPlacement::Off => return Err(self.off()),
            VisionPlacement::Cpu => cpu("inkling vision on the CPU")?,
            VisionPlacement::Body => self.body.clone(),
        };
        let encoder = Arc::new(experts.with_checkpoint(|checkpoint| {
            VisionEncoder::read(checkpoint, &device, self.score_bytes)
        })?);
        if self.load != VisionLoad::EveryImage {
            *held = Some(encoder.clone());
        }
        Ok(encoder)
    }

    fn off(&self) -> InferError {
        InferError::Unsupported {
            feature: "inkling images".into(),
            detail: "the vision encoder is off (InklingSettings::vision)".into(),
        }
    }

    /// Read the encoder now when the settings say to load at open.
    pub(super) fn open(&self, experts: &Experts) -> Result<(), InferError> {
        if self.placement != VisionPlacement::Off && self.load == VisionLoad::AtOpen {
            self.encoder(experts)?;
        }
        Ok(())
    }

    /// The rows of all `images`, in order, `[tokens, hidden]`, on the body's
    /// device.
    pub(super) fn rows(&self, experts: &Experts, images: &[Image]) -> Result<Tensor<2>, InferError> {
        if self.placement == VisionPlacement::Off {
            return Err(self.off());
        }
        let encoder = self.encoder(experts)?;
        let rows = Tensor::cat(images.iter().map(|image| encoder.encode(image)).collect(), 0);
        Ok(match self.placement {
            VisionPlacement::Cpu => Tensor::from_data(rows.into_data(), &self.body),
            _ => rows,
        })
    }
}

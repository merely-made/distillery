pub mod checkpoint;
pub mod config;
mod draft;
mod draft_block;
pub mod draft_config;
mod draft_file;
mod draft_markov;
mod experts;
mod held;
mod image;
#[cfg(feature = "model-session")]
pub mod library;
#[cfg(feature = "model-session")]
mod library_source;
mod model;
mod names;
mod ops;
mod pieces;
#[doc(hidden)]
pub mod probe;
mod provider;
pub mod quant;
mod reach;
mod settings;
mod source;
pub mod stage;
mod stored;
mod vision;
mod vision_hold;
mod vision_position;
mod weights;

pub use checkpoint::{Checkpoint, Expert};
pub use config::{InklingConfig, LoopConfig, TextConfig, VisionConfig};
pub use draft::{Draft, DraftPlacement, Opened};
pub use draft_config::DraftConfig;
pub use experts::ExpertHold;
pub use held::OrdinaryHold;
pub use image::{Blocks, Image, PixelFormat};
pub use model::{InklingModel, InklingState};
#[doc(hidden)]
pub use model::drafting::{Counters, Counts};
pub use names::ExpertFormat;
pub use pieces::{Piece, StagePieces, stage_pieces};
#[cfg(feature = "model-session")]
pub use library_source::PieceFetch;
pub use settings::InklingSettings;
pub use vision_hold::{DEFAULT_MAX_IMAGE_TOKENS, DEFAULT_VISION_SCORE_BYTES, VisionLoad, VisionPlacement};
#[cfg(feature = "chat-template")]
pub use provider::chat_template;
pub use provider::open_provider;
#[doc(hidden)]
pub use stored::direct_data;

use crate::infer::InferError;

fn bad_config(detail: impl std::fmt::Display) -> InferError {
    InferError::InvalidConfig(format!("inkling: {detail}"))
}

fn bad_weights(detail: impl std::fmt::Display) -> InferError {
    InferError::InvalidWeights(format!("inkling: {detail}"))
}

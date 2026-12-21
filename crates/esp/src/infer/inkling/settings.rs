use super::draft::DraftPlacement;
use super::experts::ExpertHold;
use super::held::OrdinaryHold;
use super::vision_hold::{DEFAULT_MAX_IMAGE_TOKENS, DEFAULT_VISION_SCORE_BYTES, VisionLoad, VisionPlacement};

#[derive(Clone, Debug)]
pub struct InklingSettings {
    pub expert_cache_bytes: usize,
    pub expert_host_cache_bytes: usize,
    pub ordinary: OrdinaryHold,
    pub experts: ExpertHold,
    pub vision: VisionPlacement,
    pub vision_load: VisionLoad,
    pub max_image_tokens: usize,
    pub vision_score_bytes: usize,
    pub draft: DraftPlacement,
    pub rewind_depth: Option<usize>,
}

impl InklingSettings {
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

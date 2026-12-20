use serde::{Deserialize, Serialize};

use super::image::Image;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCapability {
    pub model_id: String,
    pub context_window: usize,
    pub quantization: Option<String>,
    pub loader: String,
    pub streaming: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CapabilityQuery {
    pub min_context_window: usize,
    pub loader: Option<String>,
    pub require_streaming: bool,
}

impl ModelCapability {
    pub fn satisfies(&self, query: &CapabilityQuery) -> bool {
        self.context_window >= query.min_context_window
            && query.loader.as_ref().is_none_or(|l| l == &self.loader)
            && (!query.require_streaming || self.streaming)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum OutputGrammar {
    Literal {
        value: String,
    },
    JsonString {
        max_bytes: usize,
    },
    Sequence {
        items: Vec<OutputGrammar>,
    },
    Choice {
        alternatives: Vec<OutputGrammar>,
    },
}

impl OutputGrammar {
    pub fn clear_private(&mut self) {
        use zeroize::Zeroize;
        match self {
            Self::Literal { value } => value.zeroize(),
            Self::JsonString { .. } => {}
            Self::Sequence { items } => items.iter_mut().for_each(Self::clear_private),
            Self::Choice { alternatives } => alternatives.iter_mut().for_each(Self::clear_private),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Acceptance {
    #[default]
    Off,
    Exact,
    Rejection,
}

impl Acceptance {
    pub fn replays_as(self, other: Self) -> bool {
        self == other || (self != Self::Rejection && other != Self::Rejection)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationRequest {
    pub prompt: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub context: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_grammar: Option<OutputGrammar>,
    pub max_tokens: usize,
    pub temperature: f32,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<Image>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acceptance: Option<Acceptance>,
}

impl GenerationRequest {
    pub fn clear_private(&mut self) {
        use zeroize::Zeroize;
        if let Some(grammar) = &mut self.output_grammar {
            grammar.clear_private();
        }
        self.output_grammar = None;
        self.prompt.zeroize();
        self.context.zeroize();
        for stop in &mut self.stop {
            stop.zeroize();
        }
        self.stop.clear();
        self.seed.zeroize();
        for image in &mut self.images {
            image.clear_pixels();
        }
        self.images.clear();
    }

    pub fn supply_images(&mut self, supplied: &[Image]) -> Result<(), InferError> {
        if supplied.len() != self.images.len() || supplied.iter().any(|image| !image.has_pixels()) {
            return Err(InferError::InvalidRequest(format!(
                "the request records {} images and {} with pixels were supplied",
                self.images.len(),
                supplied.iter().filter(|image| image.has_pixels()).count()
            )));
        }
        if let Some(at) = self.images.iter().zip(supplied).position(|(own, given)| own != given) {
            return Err(InferError::InvalidRequest(format!(
                "supplied image {at} differs from the recorded one in size, format or hash"
            )));
        }
        self.images = supplied.to_vec();
        Ok(())
    }

    pub fn require_pixels(&self) -> Result<(), InferError> {
        if self.images.iter().any(|image| !image.has_pixels()) {
            return Err(InferError::InvalidRequest(
                "the request's images hold no pixels (read from a record); supply them with supply_images".into(),
            ));
        }
        Ok(())
    }

    pub fn refuse_images(&self, provider: &str) -> Result<(), InferError> {
        if self.images.is_empty() {
            return Ok(());
        }
        Err(InferError::Unsupported {
            feature: "images".into(),
            detail: format!("{provider} cannot take images"),
        })
    }
}

impl zeroize::Zeroize for GenerationRequest {
    fn zeroize(&mut self) {
        self.clear_private();
    }
}

impl Default for GenerationRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            context: String::new(),
            output_grammar: None,
            max_tokens: 256,
            temperature: 0.0,
            top_p: None,
            seed: None,
            stop: Vec::new(),
            images: Vec::new(),
            acceptance: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum InferError {
    PromptTooLong { length: usize, limit: usize },
    ModelNotLoaded,
    Interrupted,
    Backend(String),
    StageUnavailable(String),
    InvalidRequest(String),
    InvalidConfig(String),
    InvalidWeights(String),
    Unsupported { feature: String, detail: String },
}

impl std::fmt::Display for InferError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InferError::PromptTooLong { length, limit } => {
                write!(f, "prompt too long: {length} > {limit}")
            }
            InferError::Interrupted => write!(f, "generation interrupted at a token boundary"),
            InferError::ModelNotLoaded => write!(f, "model not loaded"),
            InferError::Backend(msg) => write!(f, "backend: {msg}"),
            InferError::StageUnavailable(msg) => write!(f, "stage unavailable: {msg}"),
            InferError::InvalidRequest(msg) => write!(f, "invalid request: {msg}"),
            InferError::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            InferError::InvalidWeights(msg) => write!(f, "invalid weights: {msg}"),
            InferError::Unsupported { feature, detail } => {
                write!(f, "unsupported {feature}: {detail}")
            }
        }
    }
}

impl std::error::Error for InferError {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionIdentity {
    pub session_id: String,
    pub prompt_template_hash: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationCheckpoint {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub placements: Vec<ExecutionPlacement>,
    pub session: Option<SessionIdentity>,
    pub request: GenerationRequest,
    pub prompt_ids: Vec<u32>,
    pub token_ids: Vec<u32>,
    pub draws: u64,
    #[serde(default)]
    pub acceptance: Acceptance,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_start: Option<usize>,
    pub text: String,
    pub complete: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionPlacement {
    pub at_token: usize,
    pub device: String,
    pub reason: String,
}

impl Drop for GenerationCheckpoint {
    fn drop(&mut self) {
        use zeroize::Zeroize;
        self.request.clear_private();
        self.prompt_ids.zeroize();
        self.token_ids.zeroize();
        self.text.zeroize();
        self.draws.zeroize();
    }
}

pub trait InferenceProvider: Send + Sync {
    fn generate_checkpointed(
        &self,
        _request: &GenerationRequest,
        _resume: Option<&GenerationCheckpoint>,
        _commit: &mut dyn FnMut(&GenerationCheckpoint) -> Result<(), InferError>,
        _stop: &mut dyn FnMut() -> bool,
    ) -> Result<GenerationCheckpoint, InferError> {
        Err(InferError::Unsupported {
            feature: "durable-generation".into(),
            detail: "this provider cannot checkpoint model tokens".into(),
        })
    }

    fn generate_streaming_controlled(
        &self,
        request: &GenerationRequest,
        on_token: &mut dyn FnMut(&str) -> std::ops::ControlFlow<()>,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<String, InferError> {
        if cancelled() {
            return Ok(String::new());
        }
        self.generate_streaming(request, &mut |fragment| {
            if cancelled() {
                std::ops::ControlFlow::Break(())
            } else {
                on_token(fragment)
            }
        })
    }

    fn session_identity(&self) -> Option<SessionIdentity> {
        None
    }

    fn capability(&self) -> &ModelCapability;

    fn generate_streaming(
        &self,
        request: &GenerationRequest,
        on_token: &mut dyn FnMut(&str) -> std::ops::ControlFlow<()>,
    ) -> Result<String, InferError>;

    fn generate(&self, request: &GenerationRequest) -> Result<String, InferError> {
        self.generate_streaming(request, &mut |_| std::ops::ControlFlow::Continue(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cap(loader: &str, window: usize, streaming: bool) -> ModelCapability {
        ModelCapability {
            model_id: "test/model".to_string(),
            context_window: window,
            quantization: None,
            loader: loader.to_string(),
            streaming,
        }
    }

    #[test]
    fn capability_satisfies_matching_query() {
        let c = cap("burn-wgpu", 4096, true);
        assert!(c.satisfies(&CapabilityQuery {
            min_context_window: 2048,
            loader: Some("burn-wgpu".to_string()),
            require_streaming: true,
        }));
    }

    #[test]
    fn capability_rejects_small_window_wrong_loader_no_streaming() {
        let c = cap("stub", 512, false);
        assert!(!c.satisfies(&CapabilityQuery {
            min_context_window: 1024,
            ..Default::default()
        }));
        assert!(!c.satisfies(&CapabilityQuery {
            loader: Some("burn-wgpu".to_string()),
            ..Default::default()
        }));
        assert!(!c.satisfies(&CapabilityQuery {
            require_streaming: true,
            ..Default::default()
        }));
    }

    #[test]
    fn capability_serde_roundtrip() {
        let c = cap("burn-wgpu", 8192, true);
        let s = serde_json::to_string(&c).unwrap();
        let back: ModelCapability = serde_json::from_str(&s).unwrap();
        assert_eq!(c, back);
    }

    #[test]
    fn infer_error_display_is_stable() {
        assert_eq!(
            InferError::PromptTooLong {
                length: 9000,
                limit: 4096
            }
            .to_string(),
            "prompt too long: 9000 > 4096"
        );
        assert_eq!(InferError::ModelNotLoaded.to_string(), "model not loaded");
    }
}

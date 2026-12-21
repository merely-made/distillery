use super::{DecideError, ModelDecision};
use eidetic::{Hash, ManifestId};
use esp::infer::Image;
use esp::infer::chat::{ChatMessage, ChatTemplate, Part};
use esp::infer::provider::{GenerationCheckpoint, SessionIdentity};
use esp::infer::{
    BoundModelSession, GenerationRequest, InferError, InferenceProvider, ModelCapability,
    ModelSession,
};
use serde_json::Value;
use std::ops::ControlFlow;
use std::sync::Arc;

pub struct ChatPrompt {
    template: Arc<ChatTemplate>,
    system: String,
    ask: String,
    variables: Value,
}

pub fn chat_prompt(
    tokenizer_config: &[u8],
    system: String,
    ask: String,
    variables: Value,
) -> Result<ChatPrompt, DecideError> {
    Ok(ChatPrompt {
        template: Arc::new(ChatTemplate::from_tokenizer_config(tokenizer_config)?),
        system,
        ask,
        variables,
    })
}

pub fn chat_prompt_from_template(
    template: ChatTemplate,
    system: String,
    ask: String,
    variables: Value,
) -> ChatPrompt {
    ChatPrompt {
        template: Arc::new(template),
        system,
        ask,
        variables,
    }
}

impl ChatPrompt {
    pub fn eos(&self) -> &str {
        self.template.eos()
    }


    pub fn render(&self, context: &str) -> Result<String, DecideError> {
        self.render_with_images(context, 0)
    }

    pub fn render_with_images(&self, context: &str, images: usize) -> Result<String, DecideError> {
        let text = format!("{context}\n{}", self.ask);
        let user = if images == 0 {
            ChatMessage::new("user", text)
        } else {
            let mut parts = vec![Part::Image {}; images];
            parts.push(Part::Text { text });
            ChatMessage::with_parts("user", parts)
        };
        let messages = [ChatMessage::new("system", self.system.as_str()), user];
        Ok(self.template.render(&messages, &self.variables)?)
    }
}

struct DecisionProvider<P> {
    bound: BoundModelSession<P>,
    template: Arc<ChatTemplate>,
}

impl<P: InferenceProvider> InferenceProvider for DecisionProvider<P> {
    fn capability(&self) -> &ModelCapability {
        self.bound.provider().capability()
    }

    fn session_identity(&self) -> Option<SessionIdentity> {
        Some(self.bound.identity())
    }

    fn generate_checkpointed(
        &self,
        request: &GenerationRequest,
        resume: Option<&GenerationCheckpoint>,
        commit: &mut dyn FnMut(&GenerationCheckpoint) -> Result<(), InferError>,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<GenerationCheckpoint, InferError> {
        let prepared = self
            .bound
            .prepare(request.clone(), self.template.source_bytes())?;
        self.bound
            .generate_prepared_checkpointed(&prepared, resume, commit, stop)
    }

    fn generate_streaming(
        &self,
        request: &GenerationRequest,
        on_token: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<String, InferError> {
        let prepared = self
            .bound
            .prepare(request.clone(), self.template.source_bytes())?;
        self.bound.generate_prepared_streaming(&prepared, on_token)
    }
}

pub struct ModelDecider {
    provider: Box<dyn InferenceProvider>,
    prompt: ChatPrompt,
}

impl ModelDecider {
    pub fn bind<P: InferenceProvider + 'static>(
        provider: P,
        base_model_ref: ManifestId,
        tokenizer_ref: ManifestId,
        prompt: ChatPrompt,
    ) -> Result<Self, DecideError> {
        let cap = provider.capability();
        let session = ModelSession {
            base_model_ref,
            model_id: cap.model_id.clone(),
            tokenizer_ref,
            prompt_template_hash: Hash::of(prompt.template.source_bytes()),
            quantization: cap.quantization.clone(),
            loader: cap.loader.clone(),
            adapters: vec![],
        };
        let bound = BoundModelSession::bind(session, provider).map_err(InferError::from)?;
        Self::from_session(bound, prompt)
    }

    pub fn from_session<P: InferenceProvider + 'static>(
        bound: BoundModelSession<P>,
        prompt: ChatPrompt,
    ) -> Result<Self, DecideError> {
        bound
            .prepare(GenerationRequest::default(), prompt.template.source_bytes())
            .map_err(InferError::from)?;
        Ok(Self {
            provider: Box::new(DecisionProvider {
                bound,
                template: Arc::clone(&prompt.template),
            }),
            prompt,
        })
    }

    pub fn decide(
        &self,
        context: &str,
        operations: &Value,
        max_tokens: usize,
    ) -> Result<ModelDecision, DecideError> {
        self.decide_until(context, operations, max_tokens, &|| false)
    }

    pub fn decide_until(
        &self,
        context: &str,
        operations: &Value,
        max_tokens: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<ModelDecision, DecideError> {
        self.decide_until_with_images(context, &[], operations, max_tokens, stop)
    }

    pub fn decide_until_with_images(
        &self,
        context: &str,
        images: &[Image],
        operations: &Value,
        max_tokens: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<ModelDecision, DecideError> {
        let rendered = self.prompt.render_with_images(context, images.len())?;
        Ok(super::decide_until_with_images(
            self.provider.as_ref(),
            &rendered,
            images,
            operations,
            max_tokens,
            stop,
        )?)
    }

    pub fn replay(
        &self,
        operations: &Value,
        recorded: &GenerationCheckpoint,
    ) -> Result<ModelDecision, DecideError> {
        Ok(super::replay(self.provider.as_ref(), operations, recorded)?)
    }

    pub fn replay_with_images(
        &self,
        operations: &Value,
        recorded: &GenerationCheckpoint,
        images: &[Image],
    ) -> Result<ModelDecision, DecideError> {
        Ok(super::replay_with_images(self.provider.as_ref(), operations, recorded, images)?)
    }
}

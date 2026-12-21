use std::collections::HashSet;
use std::ops::ControlFlow;

use eidetic::{Hash, ManifestId, ModelAdapterManifest};
use serde::{Deserialize, Serialize};

use super::provider::{GenerationCheckpoint, SessionIdentity};
use super::{GenerationRequest, InferError, InferenceProvider};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdapterSelection {
    pub manifest_ref: ManifestId,
    pub scale: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSession {
    pub base_model_ref: ManifestId,
    pub model_id: String,
    pub tokenizer_ref: ManifestId,
    pub prompt_template_hash: Hash,
    pub quantization: Option<String>,
    pub loader: String,
    pub adapters: Vec<AdapterSelection>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreparedGenerationRequest {
    pub session_id: ManifestId,
    pub request: GenerationRequest,
}

pub struct AdapterArtifact<'a> {
    pub manifest_ref: ManifestId,
    pub manifest: &'a ModelAdapterManifest,
    pub config_bytes: &'a [u8],
    pub weight_bytes: &'a [u8],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSessionError(String);

impl ModelSessionError {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl std::fmt::Display for ModelSessionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for ModelSessionError {}

impl From<ModelSessionError> for InferError {
    fn from(error: ModelSessionError) -> Self {
        InferError::InvalidConfig(format!("model session: {error}"))
    }
}

impl ModelSession {
    pub fn validate(&self) -> Result<(), ModelSessionError> {
        if self.model_id.trim().is_empty() {
            return Err(ModelSessionError::new("model_id is empty"));
        }
        if self.loader.trim().is_empty() {
            return Err(ModelSessionError::new("loader is empty"));
        }
        let mut seen = HashSet::with_capacity(self.adapters.len());
        for selection in &self.adapters {
            if !selection.scale.is_finite() || selection.scale <= 0.0 {
                return Err(ModelSessionError::new(format!(
                    "adapter {} scale must be finite and greater than zero, got {}",
                    selection.manifest_ref, selection.scale
                )));
            }
            if !seen.insert(selection.manifest_ref) {
                return Err(ModelSessionError::new(format!(
                    "adapter {} appears more than once",
                    selection.manifest_ref
                )));
            }
        }
        Ok(())
    }

    pub fn validate_adapters(
        &self,
        artifacts: &[AdapterArtifact<'_>],
    ) -> Result<(), ModelSessionError> {
        self.validate()?;
        if artifacts.len() != self.adapters.len() {
            return Err(ModelSessionError::new(format!(
                "adapter count mismatch: session selects {}, loader received {}",
                self.adapters.len(),
                artifacts.len()
            )));
        }
        for (index, (selection, artifact)) in self.adapters.iter().zip(artifacts.iter()).enumerate()
        {
            if selection.manifest_ref != artifact.manifest_ref {
                return Err(ModelSessionError::new(format!(
                    "adapter {index} order mismatch: session selects {}, loader received {}",
                    selection.manifest_ref, artifact.manifest_ref
                )));
            }
            artifact.manifest.validate().map_err(|message| {
                ModelSessionError::new(format!("adapter {index} manifest invalid: {message}"))
            })?;
            if ManifestId::of_blob(artifact.config_bytes) != artifact.manifest.adapter_config_blob {
                return Err(ModelSessionError::new(format!(
                    "adapter {index} config bytes do not match the manifest"
                )));
            }
            if ManifestId::of_blob(artifact.weight_bytes) != artifact.manifest.adapter_blob {
                return Err(ModelSessionError::new(format!(
                    "adapter {index} weight bytes do not match the manifest"
                )));
            }
            if artifact.manifest.base_model_ref != self.base_model_ref {
                return Err(ModelSessionError::new(format!(
                    "adapter {index} base model mismatch"
                )));
            }
            if artifact.manifest.tokenizer_ref != self.tokenizer_ref {
                return Err(ModelSessionError::new(format!(
                    "adapter {index} tokenizer mismatch"
                )));
            }
            if artifact.manifest.prompt_template_hash != self.prompt_template_hash {
                return Err(ModelSessionError::new(format!(
                    "adapter {index} prompt template mismatch"
                )));
            }
            if artifact.manifest.quantization_assumption != self.quantization {
                return Err(ModelSessionError::new(format!(
                    "adapter {index} quantization mismatch"
                )));
            }
            let loaders = &artifact.manifest.runtime_compat.known_loaders;
            if !loaders.iter().any(|loader| loader == &self.loader) {
                return Err(ModelSessionError::new(format!(
                    "adapter {index} was not verified for loader {}",
                    self.loader
                )));
            }
        }
        Ok(())
    }

    pub fn id(&self) -> Result<ManifestId, ModelSessionError> {
        self.validate()?;
        let bytes = serde_json::to_vec(self).map_err(|error| {
            ModelSessionError::new(format!("serialize identity envelope: {error}"))
        })?;
        Ok(ManifestId::of_blob(&bytes))
    }
}

pub struct BoundModelSession<P> {
    session: ModelSession,
    session_id: ManifestId,
    provider: P,
}

impl<P: InferenceProvider> BoundModelSession<P> {
    pub fn bind(session: ModelSession, provider: P) -> Result<Self, ModelSessionError> {
        let capability = provider.capability();
        if capability.model_id != session.model_id {
            return Err(ModelSessionError::new(format!(
                "provider model {} does not match session model {}",
                capability.model_id, session.model_id
            )));
        }
        if capability.loader != session.loader {
            return Err(ModelSessionError::new(format!(
                "provider loader {} does not match session loader {}",
                capability.loader, session.loader
            )));
        }
        if capability.quantization != session.quantization {
            return Err(ModelSessionError::new(
                "provider quantization does not match session quantization",
            ));
        }
        let session_id = session.id()?;
        Ok(Self {
            session,
            session_id,
            provider,
        })
    }

    pub fn session(&self) -> &ModelSession {
        &self.session
    }

    pub fn session_id(&self) -> ManifestId {
        self.session_id
    }

    pub fn provider(&self) -> &P {
        &self.provider
    }

    pub fn prepare(
        &self,
        request: GenerationRequest,
        prompt_template: &[u8],
    ) -> Result<PreparedGenerationRequest, ModelSessionError> {
        let actual = Hash::of(prompt_template);
        if actual != self.session.prompt_template_hash {
            return Err(ModelSessionError::new(format!(
                "prompt template mismatch: session expects {}, caller supplied {}",
                self.session.prompt_template_hash, actual
            )));
        }
        Ok(PreparedGenerationRequest {
            session_id: self.session_id,
            request,
        })
    }

    pub fn generate_prepared(
        &self,
        prepared: &PreparedGenerationRequest,
    ) -> Result<String, InferError> {
        self.generate_prepared_streaming(prepared, &mut |_| ControlFlow::Continue(()))
    }

    pub fn generate_prepared_streaming(
        &self,
        prepared: &PreparedGenerationRequest,
        on_token: &mut dyn FnMut(&str) -> ControlFlow<()>,
    ) -> Result<String, InferError> {
        self.check_prepared(prepared)?;
        self.provider
            .generate_streaming(&prepared.request, on_token)
    }

    fn check_prepared(&self, prepared: &PreparedGenerationRequest) -> Result<(), InferError> {
        if prepared.session_id != self.session_id {
            return Err(InferError::InvalidRequest(format!(
                "prepared request belongs to session {}, active session is {}",
                prepared.session_id, self.session_id
            )));
        }
        Ok(())
    }

    pub fn identity(&self) -> SessionIdentity {
        SessionIdentity {
            session_id: self.session_id.to_string(),
            prompt_template_hash: self.session.prompt_template_hash.to_string(),
        }
    }

    pub fn generate_prepared_checkpointed(
        &self,
        prepared: &PreparedGenerationRequest,
        resume: Option<&GenerationCheckpoint>,
        commit: &mut dyn FnMut(&GenerationCheckpoint) -> Result<(), InferError>,
        stop: &mut dyn FnMut() -> bool,
    ) -> Result<GenerationCheckpoint, InferError> {
        self.check_prepared(prepared)?;
        let identity = self.identity();
        if resume.is_some_and(|checkpoint| checkpoint.session.as_ref() != Some(&identity)) {
            return Err(InferError::InvalidRequest(
                "checkpoint belongs to a different exact session".into(),
            ));
        }
        let mut result = self.provider.generate_checkpointed(
            &prepared.request,
            resume,
            &mut |checkpoint| {
                let mut bound = checkpoint.clone();
                bound.session = Some(identity.clone());
                commit(&bound)
            },
            stop,
        )?;
        result.session = Some(identity);
        Ok(result)
    }
}

pub trait AdapterLoader {
    type Provider: InferenceProvider;

    fn load_session(
        &self,
        session: ModelSession,
        artifacts: &[AdapterArtifact<'_>],
    ) -> Result<BoundModelSession<Self::Provider>, InferError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::StubInferenceProvider;
    use eidetic::AdapterRuntimeCompat;

    fn adapter_manifest(session: &ModelSession, name: &str) -> ModelAdapterManifest {
        ModelAdapterManifest {
            name: name.into(),
            base_model_ref: session.base_model_ref,
            adapter_blob: ManifestId::of_blob(name.as_bytes()),
            adapter_config_blob: ManifestId::of_blob(b"{}"),
            adapter_format: "peft-lora".into(),
            adapter_format_version: "1".into(),
            runtime_compat: AdapterRuntimeCompat {
                minimum_capabilities: vec!["peft-lora".into()],
                known_loaders: vec![session.loader.clone()],
                converter_lineage: vec![],
            },
            rank: 8,
            alpha: 16.0,
            target_modules: vec!["q_proj".into()],
            tokenizer_ref: session.tokenizer_ref,
            prompt_template_hash: session.prompt_template_hash,
            quantization_assumption: session.quantization.clone(),
            training_corpus_root: None,
            training_method: serde_json::Value::Null,
            eval_results: None,
        }
    }

    fn session(adapter_refs: Vec<ManifestId>) -> ModelSession {
        ModelSession {
            base_model_ref: ManifestId::of_blob(b"base"),
            model_id: "stub/echo".into(),
            tokenizer_ref: ManifestId::of_blob(b"tokenizer"),
            prompt_template_hash: Hash::of(b"{{ prompt }}"),
            quantization: None,
            loader: "stub".into(),
            adapters: adapter_refs
                .into_iter()
                .map(|manifest_ref| AdapterSelection {
                    manifest_ref,
                    scale: 1.0,
                })
                .collect(),
        }
    }

    #[test]
    fn order_changes_session_identity() {
        let a = ManifestId::of_blob(b"adapter-a");
        let b = ManifestId::of_blob(b"adapter-b");
        assert_ne!(
            session(vec![a, b]).id().unwrap(),
            session(vec![b, a]).id().unwrap()
        );
    }

    #[test]
    fn exact_adapter_envelope_passes_and_mismatch_rejects() {
        let adapter_ref = ManifestId::of_blob(b"adapter-a");
        let session = session(vec![adapter_ref]);
        let manifest = adapter_manifest(&session, "a");
        let artifact = AdapterArtifact {
            manifest_ref: adapter_ref,
            manifest: &manifest,
            config_bytes: b"{}",
            weight_bytes: b"a",
        };
        session.validate_adapters(&[artifact]).unwrap();

        let mut mismatched = manifest;
        mismatched.tokenizer_ref = ManifestId::of_blob(b"other tokenizer");
        let artifact = AdapterArtifact {
            manifest_ref: adapter_ref,
            manifest: &mismatched,
            config_bytes: b"{}",
            weight_bytes: b"a",
        };
        assert!(
            session
                .validate_adapters(&[artifact])
                .unwrap_err()
                .to_string()
                .contains("tokenizer")
        );
    }

    #[test]
    fn prepared_request_cannot_cross_session_or_template() {
        let session = session(vec![]);
        let provider = StubInferenceProvider::new();
        let bound = BoundModelSession::bind(session, provider).unwrap();
        assert!(
            bound
                .prepare(GenerationRequest::default(), b"wrong")
                .unwrap_err()
                .to_string()
                .contains("template")
        );
        let mut prepared = bound
            .prepare(GenerationRequest::default(), b"{{ prompt }}")
            .unwrap();
        prepared.session_id = ManifestId::of_blob(b"other session");
        assert!(matches!(
            bound.generate_prepared(&prepared),
            Err(InferError::InvalidRequest(_))
        ));
    }
}

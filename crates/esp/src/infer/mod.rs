#[cfg(feature = "actor")]
pub mod actor;
#[cfg(feature = "chat-template")]
pub mod chat;
#[cfg(feature = "decoder")]
pub mod decoder;
#[cfg(feature = "gguf")]
pub mod gguf;
pub mod image;
#[cfg(feature = "inkling")]
pub mod inkling;
#[cfg(all(feature = "decoder", feature = "model-session"))]
pub mod layer_library;
#[cfg(all(feature = "decoder", feature = "model-session"))]
pub mod library;
#[cfg(feature = "model-session")]
pub mod prompt;
pub mod provider;
#[cfg(feature = "output-schema")]
pub mod schema;
#[cfg(feature = "model-session")]
pub mod session;
pub mod stub;

#[cfg(feature = "actor")]
pub use actor::{InferCommand, InferUpdate, spawn_inference_actor, spawn_inference_actor_fallible};
pub use image::{Image, PixelFormat};
pub use provider::{
    Acceptance, CapabilityQuery, GenerationRequest, InferError, InferenceProvider,
    ModelCapability, OutputGrammar,
};
#[cfg(feature = "model-session")]
pub use session::{
    AdapterArtifact, AdapterLoader, AdapterSelection, BoundModelSession, ModelSession,
    ModelSessionError, PreparedGenerationRequest,
};
pub use stub::StubInferenceProvider;

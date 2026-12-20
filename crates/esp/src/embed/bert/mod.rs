pub mod attention;
pub mod config;
pub mod construct;
pub mod embeddings;
pub mod encoder;
pub mod feed_forward;
pub mod layer;
pub mod loaded;
pub mod loader;
pub mod model;
pub mod provider;
pub mod safetensors_io;
pub mod tokenizer;
pub mod validation;
#[cfg(all(test, feature = "bert-wgpu"))]
mod wgpu_parity;

pub use attention::{BertAttention, BertSelfAttention, BertSelfOutput};
#[cfg(feature = "bert-wgpu")]
pub use burn::tensor::{Device, DeviceKind};
pub use config::{BGE_MICRO_V2, BertConfig, MINILM_L6_V2, SNOWFLAKE_ARCTIC_EMBED_XS};
pub use embeddings::BertEmbeddings;
pub use encoder::BertEncoder;
pub use feed_forward::{BertIntermediate, BertOutput};
pub use layer::BertLayer;
pub use loader::{LoaderError, ModelArtifacts};
pub use model::{BertModel, Pooling};
#[cfg(feature = "bert-wgpu")]
pub use provider::load_wgpu;
pub use provider::{BertEmbeddingProvider, from_bytes_cpu, load_cpu};
pub use tokenizer::{BertTokenizer, EncodedBatch};

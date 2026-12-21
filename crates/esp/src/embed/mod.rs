pub mod affinity;
#[cfg(feature = "persistence")]
pub mod compatible;
#[cfg(feature = "bert")]
pub mod bert;
#[cfg(feature = "goal-model")]
pub mod goal_model;
pub mod index;
#[cfg(feature = "index-burn")]
pub mod index_burn;
pub mod lexical;
#[cfg(feature = "persistence")]
pub mod persistence;
pub mod provider;
pub mod search;
pub mod sparse;
pub mod stub;

pub use affinity::{AffinityScan, affinity_pairs};
#[cfg(feature = "bert")]
pub use bert::{
    BGE_MICRO_V2, BertConfig, BertEmbeddingProvider, MINILM_L6_V2, SNOWFLAKE_ARCTIC_EMBED_XS,
};
pub use index::{IndexError, IndexVector, VectorIndex};
#[cfg(feature = "index-burn")]
pub use index_burn::cosine_top_k;
pub use lexical::{
    DEFAULT_TOKEN_NGRAM_ORDERS, HashingStats, LexicalEmbeddingProvider,
    RECOMMENDED_DIMENSIONS_SHORT_TEXT,
};
#[cfg(feature = "persistence")]
pub use persistence::{
    IndexSchema, SPARSE_INDEX_SCHEMA_REF, VECTOR_INDEX_SCHEMA_REF, list_from_eidetic,
    list_sparse_from_eidetic, load_from_eidetic, load_sparse_from_eidetic, save_sparse_to_eidetic,
    save_to_eidetic,
};
pub use provider::{EmbedError, EmbeddingProvider, SimilarityMetric};
pub use search::{SearchError, SemanticSearch};
pub use sparse::{SparseIndex, SparseVector};
pub use stub::StubEmbeddingProvider;

pub const MEANING_MODEL_MANIFEST: &str = include_str!("meaning_model.json");

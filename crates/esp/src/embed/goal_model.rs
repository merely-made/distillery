use super::provider::EmbeddingProvider;
use eidetic::models::embedding::{EmbeddingCorpusV1, EmbeddingEnvelopeV1, EmbeddingSpaceV1};
use eidetic_search::goal_model::{EmbedRole, GoalEmbedder};

pub struct EspGoalEmbedder<P: EmbeddingProvider> {
    provider: P,
    space: EmbeddingSpaceV1,
}

impl<P: EmbeddingProvider> EspGoalEmbedder<P> {
    pub fn new(provider: P) -> Result<Self, String> {
        let space = provider
            .compatibility_space()
            .ok_or("provider declares no compatibility space")?;
        space.validate()?;
        if space.dimensions != provider.dimensions() {
            return Err("compatibility space and provider dimensions differ".into());
        }
        Ok(Self { provider, space })
    }
}

impl<P: EmbeddingProvider> GoalEmbedder for EspGoalEmbedder<P> {
    fn envelope(&self) -> EmbeddingEnvelopeV1 {
        EmbeddingEnvelopeV1 {
            version: 1,
            space: self.space.clone(),
            corpus: EmbeddingCorpusV1 {
                chunker: "unset".into(),
                sources: Vec::new(),
            },
        }
    }

    fn embed(&mut self, texts: &[&str], role: EmbedRole) -> Result<Vec<Vec<f32>>, String> {
        let prefix = match role {
            EmbedRole::Query => &self.space.query_prefix,
            EmbedRole::Document => &self.space.document_prefix,
        };
        if prefix.is_empty() {
            return self.provider.embed(texts).map_err(|e| e.to_string());
        }
        let prefixed: Vec<String> = texts.iter().map(|t| format!("{prefix}{t}")).collect();
        let refs: Vec<&str> = prefixed.iter().map(String::as_str).collect();
        self.provider.embed(&refs).map_err(|e| e.to_string())
    }
}

pub const MINILM_L6_V2_MATCH_SIMILARITY_MILLI: i16 = 220;

const MINILM_L6_V2_WEIGHTS_BLAKE3: [u8; 32] = [
    128, 135, 233, 191, 151, 194, 101, 248, 67, 94, 210, 104, 115, 62, 207, 55, 145, 130, 90, 210,
    72, 80, 253, 93, 132, 216, 158, 50, 238, 58, 88, 154,
];

pub fn recommended_match_similarity_milli(space: &EmbeddingSpaceV1) -> Option<i16> {
    let weights = space.producer.artifacts.get("model.safetensors")?;
    (space.producer.name == "esp.bert-f32" && weights.as_bytes() == &MINILM_L6_V2_WEIGHTS_BLAKE3)
        .then_some(MINILM_L6_V2_MATCH_SIMILARITY_MILLI)
}

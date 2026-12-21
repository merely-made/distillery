use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f64,
    pub hidden_act: String,
    pub pad_token_id: usize,
}

impl BertConfig {
    pub fn head_dim(&self) -> usize {
        assert!(
            self.hidden_size.is_multiple_of(self.num_attention_heads),
            "BertConfig: hidden_size ({}) must be divisible by num_attention_heads ({})",
            self.hidden_size,
            self.num_attention_heads
        );
        self.hidden_size / self.num_attention_heads
    }
}

pub const MINILM_L6_V2: BertConfig = BertConfig {
    vocab_size: 30_522,
    hidden_size: 384,
    num_hidden_layers: 6,
    num_attention_heads: 12,
    intermediate_size: 1_536,
    max_position_embeddings: 512,
    type_vocab_size: 2,
    layer_norm_eps: 1.0e-12,
    hidden_act: String::new(),
    pad_token_id: 0,
};

pub const SNOWFLAKE_ARCTIC_EMBED_XS: BertConfig = BertConfig {
    vocab_size: 30_522,
    hidden_size: 384,
    num_hidden_layers: 6,
    num_attention_heads: 12,
    intermediate_size: 1_536,
    max_position_embeddings: 512,
    type_vocab_size: 2,
    layer_norm_eps: 1.0e-12,
    hidden_act: String::new(),
    pad_token_id: 0,
};

pub const BGE_MICRO_V2: BertConfig = BertConfig {
    vocab_size: 30_522,
    hidden_size: 384,
    num_hidden_layers: 3,
    num_attention_heads: 12,
    intermediate_size: 1_536,
    max_position_embeddings: 512,
    type_vocab_size: 2,
    layer_norm_eps: 1.0e-12,
    hidden_act: String::new(),
    pad_token_id: 0,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn minilm_clone() -> BertConfig {
        let mut c = MINILM_L6_V2.clone();
        c.hidden_act = "gelu".to_string();
        c
    }

    #[test]
    fn minilm_l6_v2_shape() {
        let c = minilm_clone();
        assert_eq!(c.vocab_size, 30_522);
        assert_eq!(c.hidden_size, 384);
        assert_eq!(c.num_hidden_layers, 6);
        assert_eq!(c.num_attention_heads, 12);
        assert_eq!(c.intermediate_size, 1_536);
        assert_eq!(c.max_position_embeddings, 512);
    }

    #[test]
    fn head_dim_is_integer() {
        let c = minilm_clone();
        assert_eq!(c.head_dim(), 32);
    }

    #[test]
    fn config_serde_roundtrip() {
        let c = minilm_clone();
        let json = serde_json::to_string(&c).unwrap();
        let back: BertConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(c, back);
    }

    #[test]
    fn config_deserialises_huggingface_style() {
        let json = r#"{
            "vocab_size": 30522,
            "hidden_size": 384,
            "num_hidden_layers": 6,
            "num_attention_heads": 12,
            "intermediate_size": 1536,
            "max_position_embeddings": 512,
            "type_vocab_size": 2,
            "layer_norm_eps": 1e-12,
            "hidden_act": "gelu",
            "pad_token_id": 0
        }"#;
        let c: BertConfig = serde_json::from_str(json).unwrap();
        assert_eq!(c.head_dim(), 32);
    }

    #[test]
    fn snowflake_arctic_embed_xs_shape() {
        let c = SNOWFLAKE_ARCTIC_EMBED_XS.clone();
        assert_eq!(c.hidden_size, 384);
        assert_eq!(c.num_hidden_layers, 6);
        assert_eq!(c.head_dim(), 32);
    }

    #[test]
    fn bge_micro_v2_shape() {
        let c = BGE_MICRO_V2.clone();
        assert_eq!(c.hidden_size, 384);
        assert_eq!(c.num_hidden_layers, 3);
        assert_eq!(c.head_dim(), 32);
    }

    #[test]
    fn open_source_presets_share_compatible_dimensions() {
        assert_eq!(
            MINILM_L6_V2.hidden_size,
            SNOWFLAKE_ARCTIC_EMBED_XS.hidden_size
        );
        assert_eq!(MINILM_L6_V2.hidden_size, BGE_MICRO_V2.hidden_size);
    }

    #[test]
    fn open_source_presets_serde_roundtrip() {
        for preset in [&MINILM_L6_V2, &SNOWFLAKE_ARCTIC_EMBED_XS, &BGE_MICRO_V2] {
            let mut c = preset.clone();
            c.hidden_act = "gelu".to_string();
            let json = serde_json::to_string(&c).unwrap();
            let back: BertConfig = serde_json::from_str(&json).unwrap();
            assert_eq!(c, back);
        }
    }
}

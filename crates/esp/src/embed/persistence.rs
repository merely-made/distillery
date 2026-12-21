use std::hash::Hash;

use eidetic::{
    BlobFetcher, BlobManifest, BlobSource, Hash as ContentHash, ManifestId, PrivacyClass,
    ProvenanceRecord, SchemaRef, Timestamp, TrustEnvelope, TypedPayload, list_typed, load_typed,
    save_typed,
};
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::{SparseIndex, SparseVector, VectorIndex};

const VECTOR_INDEX_SCHEMA_PAYLOAD: &[u8] = br#"{"format":"mere-native","schema_id":"embed.VectorIndex/v1","body":{"version":1,"description":"Persisted vector index over embeddings: dimensions, metric, and key->vector entries.","required":["dimensions","metric","entries"],"fields":{"dimensions":{"type":"u64"},"metric":{"type":"string"},"entries":{"type":"object"}}}}"#;

pub fn vector_index_schema_ref() -> SchemaRef {
    SchemaRef::from_id(ManifestId::from_hash(ContentHash::of(
        VECTOR_INDEX_SCHEMA_PAYLOAD,
    )))
}

pub static VECTOR_INDEX_SCHEMA_REF: std::sync::LazyLock<SchemaRef> =
    std::sync::LazyLock::new(vector_index_schema_ref);

const SPARSE_INDEX_SCHEMA_PAYLOAD: &[u8] = br#"{"format":"mere-native","schema_id":"embed.SparseIndex/v1","body":{"version":1,"description":"Persisted sparse vector index over embeddings: dimensions, metric, and key->sparse-vector entries, each vector holding its non-zero (index, weight) pairs ascending by index.","required":["dimensions","metric","entries"],"fields":{"dimensions":{"type":"u64"},"metric":{"type":"string"},"entries":{"type":"object"}}}}"#;

pub fn sparse_index_schema_ref() -> SchemaRef {
    SchemaRef::from_id(ManifestId::from_hash(ContentHash::of(
        SPARSE_INDEX_SCHEMA_PAYLOAD,
    )))
}

pub static SPARSE_INDEX_SCHEMA_REF: std::sync::LazyLock<SchemaRef> =
    std::sync::LazyLock::new(sparse_index_schema_ref);

pub trait IndexSchema {
    fn schema_ref() -> SchemaRef;
}

impl IndexSchema for Vec<f32> {
    fn schema_ref() -> SchemaRef {
        *VECTOR_INDEX_SCHEMA_REF
    }
}

impl IndexSchema for SparseVector {
    fn schema_ref() -> SchemaRef {
        *SPARSE_INDEX_SCHEMA_REF
    }
}

impl<K, V> TypedPayload for VectorIndex<K, V>
where
    K: Hash + Eq + Clone + Serialize + DeserializeOwned,
    V: IndexSchema + Serialize + DeserializeOwned,
{
    fn schema_ref() -> SchemaRef {
        V::schema_ref()
    }
}

pub async fn save_to_eidetic<K>(
    store: &mut dyn eidetic::Store,
    index: &VectorIndex<K>,
    privacy: PrivacyClass,
    provenance: ProvenanceRecord,
    trust: TrustEnvelope,
    created_at: Timestamp,
) -> eidetic::Result<ManifestId>
where
    K: Hash + Eq + Clone + Serialize + DeserializeOwned,
{
    save_index(store, index, privacy, provenance, trust, created_at).await
}

pub async fn save_sparse_to_eidetic<K>(
    store: &mut dyn eidetic::Store,
    index: &SparseIndex<K>,
    privacy: PrivacyClass,
    provenance: ProvenanceRecord,
    trust: TrustEnvelope,
    created_at: Timestamp,
) -> eidetic::Result<ManifestId>
where
    K: Hash + Eq + Clone + Serialize + DeserializeOwned,
{
    save_index(store, index, privacy, provenance, trust, created_at).await
}

async fn save_index<K, V>(
    store: &mut dyn eidetic::Store,
    index: &VectorIndex<K, V>,
    privacy: PrivacyClass,
    provenance: ProvenanceRecord,
    trust: TrustEnvelope,
    created_at: Timestamp,
) -> eidetic::Result<ManifestId>
where
    K: Hash + Eq + Clone + Serialize + DeserializeOwned,
    V: IndexSchema + Serialize + DeserializeOwned,
{
    save_typed(
        store,
        index,
        Vec::<BlobSource>::new(),
        privacy,
        provenance,
        trust,
        created_at,
    )
    .await
}

pub async fn list_from_eidetic<K>(
    store: &mut dyn eidetic::Store,
) -> eidetic::Result<Vec<BlobManifest>>
where
    K: Hash + Eq + Clone + Serialize + DeserializeOwned,
{
    list_typed::<VectorIndex<K, Vec<f32>>>(store).await
}

pub async fn list_sparse_from_eidetic<K>(
    store: &mut dyn eidetic::Store,
) -> eidetic::Result<Vec<BlobManifest>>
where
    K: Hash + Eq + Clone + Serialize + DeserializeOwned,
{
    list_typed::<VectorIndex<K, SparseVector>>(store).await
}

pub async fn load_from_eidetic<K>(
    store: &mut dyn eidetic::Store,
    fetcher: &mut dyn BlobFetcher,
    id: ManifestId,
) -> eidetic::Result<Option<VectorIndex<K>>>
where
    K: Hash + Eq + Clone + Serialize + DeserializeOwned,
{
    load_typed::<VectorIndex<K, Vec<f32>>>(store, fetcher, id).await
}

pub async fn load_sparse_from_eidetic<K>(
    store: &mut dyn eidetic::Store,
    fetcher: &mut dyn BlobFetcher,
    id: ManifestId,
) -> eidetic::Result<Option<SparseIndex<K>>>
where
    K: Hash + Eq + Clone + Serialize + DeserializeOwned,
{
    load_typed::<VectorIndex<K, SparseVector>>(store, fetcher, id).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::SimilarityMetric;
    use eidetic::{ModerationState, ProvenanceOrigin, TrustLevel};

    use muniment::Backend as _;
    use muniment::MemoryBackend as InMemoryStore;

    fn make_index() -> VectorIndex<u32> {
        let mut idx = VectorIndex::<u32>::new(3, SimilarityMetric::Cosine);
        idx.insert(1, vec![1.0, 0.0, 0.0]).unwrap();
        idx.insert(2, vec![0.0, 1.0, 0.0]).unwrap();
        idx.insert(3, vec![0.5, 0.5, 0.0]).unwrap();
        idx
    }

    fn test_provenance() -> ProvenanceRecord {
        ProvenanceRecord {
            origin: ProvenanceOrigin::Generated,
            upstream: Vec::new(),
            tooling: Some("embed-test".to_string()),
            generated_at: Timestamp(0),
        }
    }

    fn test_trust() -> TrustEnvelope {
        TrustEnvelope {
            level: TrustLevel::SelfAsserted,
            signatures: Vec::new(),
            moderation_state: ModerationState::Unreviewed,
        }
    }

    #[test]
    fn save_and_load_roundtrip() {
        pollster::block_on(async {
            let mut store = InMemoryStore::default();
            let mut fetcher = eidetic::NoFetcher;
            let original = make_index();

            let id = save_to_eidetic(
                &mut store,
                &original,
                PrivacyClass::LocalOnly,
                test_provenance(),
                test_trust(),
                Timestamp(0),
            )
            .await
            .unwrap();

            let loaded: VectorIndex<u32> = load_from_eidetic(&mut store, &mut fetcher, id)
                .await
                .unwrap()
                .expect("manifest present after save");

            assert_eq!(loaded.dimensions(), original.dimensions());
            assert_eq!(loaded.metric(), original.metric());
            assert_eq!(loaded.len(), original.len());
            for (k, v) in original.iter() {
                assert_eq!(loaded.get(k), Some(v));
            }
        });
    }

    #[test]
    fn load_missing_returns_none() {
        pollster::block_on(async {
            let mut store = InMemoryStore::default();
            let mut fetcher = eidetic::NoFetcher;
            let unknown = ManifestId::of_blob(b"never-saved-vector-index");
            let loaded: Option<VectorIndex<u32>> =
                load_from_eidetic(&mut store, &mut fetcher, unknown)
                    .await
                    .unwrap();
            assert!(loaded.is_none());
        });
    }

    #[test]
    fn save_overwrites_via_content_addressing() {
        pollster::block_on(async {
            let mut store = InMemoryStore::default();
            let mut fetcher = eidetic::NoFetcher;

            let first = make_index();
            let id_first = save_to_eidetic(
                &mut store,
                &first,
                PrivacyClass::LocalOnly,
                test_provenance(),
                test_trust(),
                Timestamp(0),
            )
            .await
            .unwrap();

            let mut second = first.clone();
            second.insert(99, vec![0.0, 0.0, 1.0]).unwrap();
            let id_second = save_to_eidetic(
                &mut store,
                &second,
                PrivacyClass::LocalOnly,
                test_provenance(),
                test_trust(),
                Timestamp(0),
            )
            .await
            .unwrap();

            assert_ne!(id_first, id_second, "different content -> different ids");

            let loaded_second: VectorIndex<u32> =
                load_from_eidetic(&mut store, &mut fetcher, id_second)
                    .await
                    .unwrap()
                    .unwrap();
            assert_eq!(loaded_second.len(), 4);
            assert!(loaded_second.contains(&99));

            let loaded_first: VectorIndex<u32> =
                load_from_eidetic(&mut store, &mut fetcher, id_first)
                    .await
                    .unwrap()
                    .unwrap();
            assert_eq!(loaded_first.len(), 3);
        });
    }

    #[test]
    fn empty_index_roundtrips() {
        pollster::block_on(async {
            let mut store = InMemoryStore::default();
            let mut fetcher = eidetic::NoFetcher;
            let empty: VectorIndex<u32> = VectorIndex::new(8, SimilarityMetric::DotProduct);
            let id = save_to_eidetic(
                &mut store,
                &empty,
                PrivacyClass::LocalOnly,
                test_provenance(),
                test_trust(),
                Timestamp(0),
            )
            .await
            .unwrap();
            let loaded: VectorIndex<u32> = load_from_eidetic(&mut store, &mut fetcher, id)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(loaded.dimensions(), 8);
            assert_eq!(loaded.metric(), SimilarityMetric::DotProduct);
            assert!(loaded.is_empty());
        });
    }

    #[test]
    fn schema_ref_is_stable() {
        assert_eq!(vector_index_schema_ref(), *VECTOR_INDEX_SCHEMA_REF);
        assert_eq!(sparse_index_schema_ref(), *SPARSE_INDEX_SCHEMA_REF);
        assert_ne!(*VECTOR_INDEX_SCHEMA_REF, *SPARSE_INDEX_SCHEMA_REF);
    }

    fn make_sparse_index() -> SparseIndex<u32> {
        let provider = crate::embed::LexicalEmbeddingProvider::new(256).unwrap();
        let mut idx = SparseIndex::<u32>::new(256, SimilarityMetric::Cosine);
        for (key, text) in [(1u32, "rust async runtime"), (2, "italian dinner"), (3, "")] {
            idx.insert(key, provider.embed_sparse_one(text)).unwrap();
        }
        idx
    }

    #[test]
    fn sparse_save_and_load_roundtrip() {
        pollster::block_on(async {
            let mut store = InMemoryStore::default();
            let mut fetcher = eidetic::NoFetcher;
            let original = make_sparse_index();

            let id = save_sparse_to_eidetic(
                &mut store,
                &original,
                PrivacyClass::LocalOnly,
                test_provenance(),
                test_trust(),
                Timestamp(0),
            )
            .await
            .unwrap();

            let listed = list_sparse_from_eidetic::<u32>(&mut store).await.unwrap();
            assert!(listed.iter().any(|m| m.id == id));

            let loaded: SparseIndex<u32> = load_sparse_from_eidetic(&mut store, &mut fetcher, id)
                .await
                .unwrap()
                .expect("manifest present after save");
            assert_eq!(loaded.dimensions(), original.dimensions());
            assert_eq!(loaded.metric(), original.metric());
            assert_eq!(loaded.len(), original.len());
            for (k, v) in original.iter() {
                assert_eq!(loaded.get(k), Some(v));
            }
            let query = crate::embed::LexicalEmbeddingProvider::new(256)
                .unwrap()
                .embed_sparse_one("rust runtime");
            assert_eq!(
                loaded.nearest(&query, 3).unwrap(),
                original.nearest(&query, 3).unwrap()
            );
        });
    }

    #[test]
    fn a_sparse_manifest_is_not_readable_as_a_dense_one() {
        pollster::block_on(async {
            let mut store = InMemoryStore::default();
            let mut fetcher = eidetic::NoFetcher;
            let id = save_sparse_to_eidetic(
                &mut store,
                &make_sparse_index(),
                PrivacyClass::LocalOnly,
                test_provenance(),
                test_trust(),
                Timestamp(0),
            )
            .await
            .unwrap();
            let mistyped: eidetic::Result<Option<VectorIndex<u32>>> =
                load_from_eidetic(&mut store, &mut fetcher, id).await;
            assert!(mistyped.is_err(), "separate schemas must catch the mix-up");
            assert!(list_from_eidetic::<u32>(&mut store).await.unwrap().is_empty());
        });
    }

    #[test]
    fn corrupted_blob_returns_error() {
        pollster::block_on(async {
            let mut store = InMemoryStore::default();
            let mut fetcher = eidetic::NoFetcher;
            let index = make_index();
            let id = save_to_eidetic(
                &mut store,
                &index,
                PrivacyClass::LocalOnly,
                test_provenance(),
                test_trust(),
                Timestamp(0),
            )
            .await
            .unwrap();

            let blob_key = format!("blob:{}", id.0.to_hex());
            store
                .put(&blob_key, b"not valid index bytes")
                .await
                .unwrap();

            let result: eidetic::Result<Option<VectorIndex<u32>>> =
                load_from_eidetic(&mut store, &mut fetcher, id).await;
            assert!(result.is_err());
        });
    }
}

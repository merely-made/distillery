use crate::ident::{ImplementationId, ResourceId};
use crate::namespace::{BoxFuture, JobNamespaceView};
use crate::resource::{JobControl, MeshResource, Prepared, ResourceDescriptor, ResourceError};
use crate::resources::lexical_codec::{LexicalBatch, embed_batch};
use crate::spec::{ComputeClass, ResourceRequirements, VerificationClass};

pub const MEMORY_FLOOR_MIB: u32 = 128;

pub const TEXTS: &str = "texts";
pub const VECTORS: &str = "vectors";

pub struct LexicalEmbedResource {
    descriptor: ResourceDescriptor,
}

impl LexicalEmbedResource {
    pub fn new() -> Self {
        Self {
            descriptor: ResourceDescriptor {
                resource: ResourceId::parse("esp.embed.lexical/v1").expect("well-formed id"),
                implementation: ImplementationId::parse("mesh.lexical.fnv1a/v1")
                    .expect("well-formed id"),
                requires: ResourceRequirements {
                    memory_mib: MEMORY_FLOOR_MIB,
                    compute: ComputeClass::Cpu,
                },
                verification: VerificationClass::ExactBytes,
            },
        }
    }
}

impl Default for LexicalEmbedResource {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshResource for LexicalEmbedResource {
    fn descriptor(&self) -> &ResourceDescriptor {
        &self.descriptor
    }

    fn prepare<'a>(
        &'a self,
        namespace: &'a JobNamespaceView<'a>,
    ) -> BoxFuture<'a, Result<Prepared, ResourceError>> {
        Box::pin(async move {
            let bytes = namespace.read(TEXTS).await?;
            let batch = LexicalBatch::decode(&bytes)
                .map_err(|err| ResourceError::input(TEXTS, err.to_string()))?;
            Ok(Prepared::new(batch))
        })
    }

    fn execute<'a>(
        &'a self,
        prepared: Prepared,
        control: &'a JobControl,
    ) -> BoxFuture<'a, Result<Vec<u8>, ResourceError>> {
        Box::pin(async move {
            control.check()?;
            let batch = prepared.take::<LexicalBatch>()?;
            let vectors =
                embed_batch(&batch).map_err(|err| ResourceError::Backend(err.to_string()))?;
            control.check()?;
            Ok(vectors.encode())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::namespace::MemoryBlobSpace;
    use crate::registry::{ResourceRegistry, Verdict, run_job, verify_output};
    use crate::resources::lexical_codec::{LexicalVectors, run_canonical};
    use crate::spec::{DeterminismClass, JobSpec};
    use std::sync::Arc;

    fn batch() -> LexicalBatch {
        LexicalBatch::new(
            64,
            vec![
                "async rust programming".to_string(),
                "rust runtime internals".to_string(),
                "italian dinner recipes".to_string(),
            ],
        )
    }

    fn spec(blob: proofs::BlobRef) -> JobSpec {
        JobSpec::simple(
            ResourceId::parse("esp.embed.lexical/v1").unwrap(),
            TEXTS,
            blob,
            VECTORS,
            64 * 1024,
            DeterminismClass::Exact,
        )
    }

    fn registry() -> ResourceRegistry {
        let mut registry = ResourceRegistry::new();
        registry
            .register(Arc::new(LexicalEmbedResource::new()))
            .unwrap();
        registry
    }

    #[tokio::test]
    async fn a_batch_embeds_in_input_order_and_reruns_identically() {
        let space = MemoryBlobSpace::in_memory();
        let blob = space.put(&batch().encode()).await.unwrap();
        let spec = spec(blob);
        let (_handle, control) = JobControl::new();

        let output = run_job(&registry(), &spec, &space, &space, &control)
            .await
            .unwrap();
        let bytes = space.get(&output.blob).await.unwrap().unwrap();
        let vectors = LexicalVectors::decode(&bytes).unwrap();
        assert_eq!(vectors.dimensions, 64);
        assert_eq!(vectors.vectors.len(), 3);
        assert!(vectors.vectors.iter().all(|v| v.len() == 64));

        let cosine = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        assert!(
            cosine(&vectors.vectors[0], &vectors.vectors[1])
                > cosine(&vectors.vectors[0], &vectors.vectors[2])
        );

        assert_eq!(
            verify_output(&registry(), &spec, &output, &space, &space, &control)
                .await
                .unwrap(),
            Verdict::Reproduced {
                by: ImplementationId::parse("mesh.lexical.fnv1a/v1").unwrap()
            }
        );
    }

    #[tokio::test]
    async fn a_non_canonical_input_is_refused_as_input_not_as_a_crash() {
        let space = MemoryBlobSpace::in_memory();
        let blob = space.put(b"not a canonical batch").await.unwrap();
        let (_handle, control) = JobControl::new();
        let err = run_job(&registry(), &spec(blob), &space, &space, &control)
            .await
            .unwrap_err();
        assert!(
            format!("{err}").contains("texts"),
            "the failure names the offending slot: {err}"
        );
    }

    #[test]
    fn lexical_determinism_receipt() {
        let canonical = run_canonical(&batch().encode()).unwrap();
        let digest = blake3::hash(&canonical);
        assert_eq!(
            digest.to_hex().as_str(),
            "4d0f647fa7f15639aad9591ae9e466d48d9d029ef581d3a6d25ca10e5258aa01",
            "canonical lexical output digest moved; \
             re-run the wasm probe before re-pinning it"
        );
        assert_eq!(canonical.len(), 24 + 9 + 3 * 64 * 4);
    }
}

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::ident::{ImplementationId, ResourceId};
use crate::namespace::{BlobSink, BlobSource, JobNamespaceView, MemoryBlobSpace, NamespaceError};
use crate::resource::{JobControl, MeshResource, ResourceError, RunContext};
use crate::resources::{legacy_resource_id, register_builtin};
use crate::spec::{
    DeterminismClass, HostFacts, JobOutput, JobSpec, OutputError, SpecError, VerificationClass,
};
use crate::wire::JobKind;

#[derive(Clone, Default)]
pub struct ResourceRegistry {
    adapters: BTreeMap<ResourceId, Arc<dyn MeshResource>>,
}

impl ResourceRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn builtin() -> Self {
        let mut registry = Self::new();
        register_builtin(&mut registry).expect("built-in adapters register cleanly");
        registry
    }

    pub fn register(&mut self, adapter: Arc<dyn MeshResource>) -> Result<(), RegistryError> {
        let descriptor = adapter.descriptor();
        descriptor.resource.validate()?;
        descriptor.implementation.validate()?;
        let id = descriptor.resource.clone();
        if self.adapters.contains_key(&id) {
            return Err(RegistryError::Duplicate(id));
        }
        self.adapters.insert(id, adapter);
        Ok(())
    }

    pub fn get(&self, resource: &ResourceId) -> Option<&Arc<dyn MeshResource>> {
        self.adapters.get(resource)
    }

    pub fn resources(&self) -> impl Iterator<Item = &ResourceId> {
        self.adapters.keys()
    }

    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn offers(&self, spec: &JobSpec, facts: &HostFacts) -> bool {
        let Some(adapter) = self.get(&spec.resource) else {
            return false;
        };
        let descriptor = adapter.descriptor();
        spec.requirements.satisfied_by(facts)
            && descriptor.requires.satisfied_by(facts)
            && descriptor.verification.satisfies(spec.determinism)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RegistryError {
    #[error("adapter identity: {0}")]
    Ident(#[from] crate::ident::IdentError),
    #[error("resource {0} is already registered")]
    Duplicate(ResourceId),
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RunError {
    #[error(transparent)]
    Spec(#[from] SpecError),
    #[error("no adapter registered for resource {0}")]
    UnknownResource(ResourceId),
    #[error("resource declares {declared:?} against a {asked:?} ask")]
    VerificationTooWeak {
        declared: DeterminismClass,
        asked: DeterminismClass,
    },
    #[error(transparent)]
    Resource(#[from] ResourceError),
    #[error(transparent)]
    Namespace(#[from] NamespaceError),
    #[error(transparent)]
    Output(#[from] OutputError),
}

pub async fn run_job(
    registry: &ResourceRegistry,
    spec: &JobSpec,
    source: &dyn BlobSource,
    sink: &dyn BlobSink,
    control: &JobControl,
) -> Result<JobOutput, RunError> {
    run_job_inner(registry, spec, source, sink, control, None).await
}

pub async fn run_job_for(
    registry: &ResourceRegistry,
    context: RunContext,
    spec: &JobSpec,
    source: &dyn BlobSource,
    sink: &dyn BlobSink,
    control: &JobControl,
) -> Result<JobOutput, RunError> {
    run_job_inner(registry, spec, source, sink, control, Some(context)).await
}

async fn run_job_inner(
    registry: &ResourceRegistry,
    spec: &JobSpec,
    source: &dyn BlobSource,
    sink: &dyn BlobSink,
    control: &JobControl,
    context: Option<RunContext>,
) -> Result<JobOutput, RunError> {
    spec.validate()?;
    let adapter = registry
        .get(&spec.resource)
        .ok_or_else(|| RunError::UnknownResource(spec.resource.clone()))?;
    let descriptor = adapter.descriptor().clone();
    if !descriptor.verification.satisfies(spec.determinism) {
        return Err(RunError::VerificationTooWeak {
            declared: descriptor.verification.class(),
            asked: spec.determinism,
        });
    }

    let view = JobNamespaceView::grant(spec, source, sink);
    let prepared = adapter.prepare(&view).await?;
    control.check().map_err(ResourceError::from)?;
    let bytes = match context {
        Some(context) => adapter.execute_for(prepared, control, context).await?,
        None => adapter.execute(prepared, control).await?,
    };
    let commit = view.commit(&spec.output.name, &bytes).await?;

    let output = JobOutput {
        name: commit.name,
        blob: commit.blob,
        resource: descriptor.resource,
        implementation: descriptor.implementation,
        verification: descriptor.verification,
    };
    output.validate_against(spec)?;
    Ok(output)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Reproduced { by: ImplementationId },
    Diverged {
        rerun: proofs::BlobRef,
        by: ImplementationId,
    },
    NotCheckable { class: DeterminismClass },
    Unavailable { resource: ResourceId },
}

pub async fn verify_output(
    registry: &ResourceRegistry,
    spec: &JobSpec,
    output: &JobOutput,
    source: &dyn BlobSource,
    sink: &dyn BlobSink,
    control: &JobControl,
) -> Result<Verdict, RunError> {
    output.validate_against(spec)?;
    let Some(adapter) = registry.get(&spec.resource) else {
        return Ok(Verdict::Unavailable {
            resource: spec.resource.clone(),
        });
    };
    let by = adapter.descriptor().implementation.clone();
    if output.verification != VerificationClass::ExactBytes {
        return Ok(Verdict::NotCheckable {
            class: output.verification.class(),
        });
    }
    let rerun = run_job(registry, spec, source, sink, control).await?;
    if rerun.blob == output.blob {
        Ok(Verdict::Reproduced { by })
    } else {
        Ok(Verdict::Diverged {
            rerun: rerun.blob,
            by,
        })
    }
}

pub async fn run_legacy(
    registry: &ResourceRegistry,
    kind: JobKind,
    payload: &[u8],
    control: &JobControl,
) -> Result<Vec<u8>, RunError> {
    let scratch = MemoryBlobSpace::in_memory();
    let blob = scratch.put(payload).await?;
    let spec = JobSpec::simple(
        legacy_resource_id(kind),
        "payload",
        blob,
        "result",
        crate::spec::MAX_OUTPUT_BYTES,
        DeterminismClass::Exact,
    );
    let output = run_job(registry, &spec, &scratch, &scratch, control).await?;
    scratch
        .get(&output.blob)
        .await?
        .ok_or_else(|| RunError::Namespace(NamespaceError::MissingBlob("result".to_string())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ident::ImplementationId;
    use crate::namespace::BoxFuture;
    use crate::resource::{Prepared, ResourceDescriptor};
    use crate::spec::{ComputeClass, ResourceRequirements};
    use proofs::BlobRef;

    struct ReverseResource {
        descriptor: ResourceDescriptor,
    }

    impl ReverseResource {
        fn new() -> Self {
            Self {
                descriptor: ResourceDescriptor {
                    resource: ResourceId::parse("test.reverse/v1").unwrap(),
                    implementation: ImplementationId::parse("test.reverse.std/v1").unwrap(),
                    requires: ResourceRequirements::cpu(),
                    verification: VerificationClass::ExactBytes,
                },
            }
        }
    }

    impl MeshResource for ReverseResource {
        fn descriptor(&self) -> &ResourceDescriptor {
            &self.descriptor
        }

        fn prepare<'a>(
            &'a self,
            namespace: &'a JobNamespaceView<'a>,
        ) -> BoxFuture<'a, Result<Prepared, ResourceError>> {
            Box::pin(async move { Ok(Prepared::new(namespace.read("payload").await?)) })
        }

        fn execute<'a>(
            &'a self,
            prepared: Prepared,
            control: &'a JobControl,
        ) -> BoxFuture<'a, Result<Vec<u8>, ResourceError>> {
            Box::pin(async move {
                control.check()?;
                let mut bytes = prepared.take::<Vec<u8>>()?;
                bytes.reverse();
                Ok(bytes)
            })
        }
    }

    struct ObservedResource {
        descriptor: ResourceDescriptor,
    }

    impl MeshResource for ObservedResource {
        fn descriptor(&self) -> &ResourceDescriptor {
            &self.descriptor
        }

        fn prepare<'a>(
            &'a self,
            _namespace: &'a JobNamespaceView<'a>,
        ) -> BoxFuture<'a, Result<Prepared, ResourceError>> {
            Box::pin(async move { Ok(Prepared::new(())) })
        }

        fn execute<'a>(
            &'a self,
            _prepared: Prepared,
            _control: &'a JobControl,
        ) -> BoxFuture<'a, Result<Vec<u8>, ResourceError>> {
            Box::pin(async move { Ok(b"whatever this device saw".to_vec()) })
        }
    }

    fn observed() -> ObservedResource {
        ObservedResource {
            descriptor: ResourceDescriptor {
                resource: ResourceId::parse("test.observed/v1").unwrap(),
                implementation: ImplementationId::parse("test.observed.std/v1").unwrap(),
                requires: ResourceRequirements::cpu(),
                verification: VerificationClass::ProducerOnly,
            },
        }
    }

    fn reverse_spec(blob: BlobRef) -> JobSpec {
        JobSpec::simple(
            ResourceId::parse("test.reverse/v1").unwrap(),
            "payload",
            blob,
            "result",
            64,
            DeterminismClass::Exact,
        )
    }

    #[tokio::test]
    async fn a_test_resource_runs_end_to_end_without_touching_wire_or_fold() {
        let mut registry = ResourceRegistry::new();
        registry.register(Arc::new(ReverseResource::new())).unwrap();
        let space = MemoryBlobSpace::in_memory();
        let blob = space.put(b"abcdef").await.unwrap();
        let spec = reverse_spec(blob);
        let (_handle, control) = JobControl::new();

        let output = run_job(&registry, &spec, &space, &space, &control)
            .await
            .unwrap();
        assert_eq!(output.name, "result");
        assert_eq!(output.blob, BlobRef::blake3(b"fedcba"));
        assert_eq!(
            space.get(&output.blob).await.unwrap(),
            Some(b"fedcba".to_vec())
        );

        let verdict = verify_output(&registry, &spec, &output, &space, &space, &control)
            .await
            .unwrap();
        assert_eq!(
            verdict,
            Verdict::Reproduced {
                by: ImplementationId::parse("test.reverse.std/v1").unwrap()
            }
        );
    }

    #[tokio::test]
    async fn an_unknown_resource_and_a_duplicate_registration_are_refused() {
        let mut registry = ResourceRegistry::new();
        registry.register(Arc::new(ReverseResource::new())).unwrap();
        assert_eq!(
            registry.register(Arc::new(ReverseResource::new())),
            Err(RegistryError::Duplicate(
                ResourceId::parse("test.reverse/v1").unwrap()
            ))
        );

        let space = MemoryBlobSpace::in_memory();
        let blob = space.put(b"x").await.unwrap();
        let mut spec = reverse_spec(blob);
        spec.resource = ResourceId::parse("test.absent/v1").unwrap();
        let (_handle, control) = JobControl::new();
        assert!(matches!(
            run_job(&registry, &spec, &space, &space, &control).await,
            Err(RunError::UnknownResource(_))
        ));

        let output = JobOutput {
            name: "result".to_string(),
            blob: BlobRef::blake3(b"whatever"),
            resource: spec.resource.clone(),
            implementation: ImplementationId::parse("someone.else/v1").unwrap(),
            verification: VerificationClass::ExactBytes,
        };
        assert_eq!(
            verify_output(&registry, &spec, &output, &space, &space, &control)
                .await
                .unwrap(),
            Verdict::Unavailable {
                resource: ResourceId::parse("test.absent/v1").unwrap()
            }
        );
    }

    #[tokio::test]
    async fn a_second_implementation_of_an_exact_resource_must_agree() {
        struct WrongReverse(ResourceDescriptor);

        impl MeshResource for WrongReverse {
            fn descriptor(&self) -> &ResourceDescriptor {
                &self.0
            }

            fn prepare<'a>(
                &'a self,
                namespace: &'a JobNamespaceView<'a>,
            ) -> BoxFuture<'a, Result<Prepared, ResourceError>> {
                Box::pin(async move { Ok(Prepared::new(namespace.read("payload").await?)) })
            }

            fn execute<'a>(
                &'a self,
                prepared: Prepared,
                _control: &'a JobControl,
            ) -> BoxFuture<'a, Result<Vec<u8>, ResourceError>> {
                Box::pin(async move { prepared.take::<Vec<u8>>() })
            }
        }

        let space = MemoryBlobSpace::in_memory();
        let blob = space.put(b"abcdef").await.unwrap();
        let spec = reverse_spec(blob);
        let (_handle, control) = JobControl::new();

        let mut honest = ResourceRegistry::new();
        honest.register(Arc::new(ReverseResource::new())).unwrap();
        let output = run_job(&honest, &spec, &space, &space, &control)
            .await
            .unwrap();

        let mut broken = ResourceRegistry::new();
        broken
            .register(Arc::new(WrongReverse(ResourceDescriptor {
                resource: ResourceId::parse("test.reverse/v1").unwrap(),
                implementation: ImplementationId::parse("test.reverse.broken/v1").unwrap(),
                requires: ResourceRequirements::cpu(),
                verification: VerificationClass::ExactBytes,
            })))
            .unwrap();

        let verdict = verify_output(&broken, &spec, &output, &space, &space, &control)
            .await
            .unwrap();
        assert_eq!(
            verdict,
            Verdict::Diverged {
                rerun: BlobRef::blake3(b"abcdef"),
                by: ImplementationId::parse("test.reverse.broken/v1").unwrap()
            },
            "divergence names the build that disagreed, so it is attributable"
        );
    }

    #[tokio::test]
    async fn a_weaker_resource_may_not_answer_a_stronger_ask() {
        let mut registry = ResourceRegistry::new();
        registry.register(Arc::new(observed())).unwrap();
        let space = MemoryBlobSpace::in_memory();
        let blob = space.put(b"x").await.unwrap();
        let mut spec = reverse_spec(blob);
        spec.resource = ResourceId::parse("test.observed/v1").unwrap();
        let (_handle, control) = JobControl::new();

        assert!(matches!(
            run_job(&registry, &spec, &space, &space, &control).await,
            Err(RunError::VerificationTooWeak { .. })
        ));
        assert!(!registry.offers(&spec, &HostFacts::cpu(1024)));

        spec.determinism = DeterminismClass::Observed;
        assert!(registry.offers(&spec, &HostFacts::cpu(1024)));
        let output = run_job(&registry, &spec, &space, &space, &control)
            .await
            .unwrap();
        assert_eq!(
            verify_output(&registry, &spec, &output, &space, &space, &control)
                .await
                .unwrap(),
            Verdict::NotCheckable {
                class: DeterminismClass::Observed
            }
        );
    }

    #[tokio::test]
    async fn a_cancelled_run_commits_nothing() {
        let mut registry = ResourceRegistry::new();
        registry.register(Arc::new(ReverseResource::new())).unwrap();
        let space = MemoryBlobSpace::in_memory();
        let blob = space.put(b"abcdef").await.unwrap();
        let spec = reverse_spec(blob);
        let (handle, control) = JobControl::new();
        handle.cancel();

        assert!(matches!(
            run_job(&registry, &spec, &space, &space, &control).await,
            Err(RunError::Resource(ResourceError::Cancelled(_)))
        ));
        assert_eq!(
            space.get(&BlobRef::blake3(b"fedcba")).await.unwrap(),
            None,
            "a cancelled run leaves no output in the blob space"
        );
    }

    #[tokio::test]
    async fn host_capability_gates_selection() {
        let registry = ResourceRegistry::builtin();
        let space = MemoryBlobSpace::in_memory();
        let blob = space.put(b"x").await.unwrap();
        let mut spec = JobSpec::simple(
            legacy_resource_id(JobKind::Echo),
            "payload",
            blob,
            "result",
            64,
            DeterminismClass::Exact,
        );
        assert!(registry.offers(&spec, &HostFacts::cpu(1024)));

        spec.requirements = ResourceRequirements {
            memory_mib: 0,
            compute: ComputeClass::Gpu,
        };
        assert!(
            !registry.offers(&spec, &HostFacts::cpu(1024)),
            "a CPU-only device does not take a GPU job"
        );
    }

    #[tokio::test]
    async fn the_m1_kinds_run_through_the_v2_route() {
        let registry = ResourceRegistry::builtin();
        let (_handle, control) = JobControl::new();
        assert_eq!(
            run_legacy(&registry, JobKind::Echo, b"abc", &control)
                .await
                .unwrap(),
            b"abc".to_vec()
        );
        let hashed = run_legacy(&registry, JobKind::Blake3, b"abc", &control)
            .await
            .unwrap();
        assert_eq!(hashed, blake3::hash(b"abc").as_bytes().to_vec());
    }
}

use std::sync::Arc;

use eidetic::models::{
    EvalMetric, EvalReport, EvalTally, OpaqueBlob, TrainingCorpus, load_training_corpus,
};
use eidetic::typed::{load_typed, save_typed};
use eidetic::{
    AdapterRuntimeCompat, Hash, ManifestId, ModelAdapterManifest, ModelLibrary, NoFetcher,
    PrivacyClass, ProvenanceRecord, Store, Timestamp, TrustEnvelope,
};
#[cfg(feature = "trainer-autodiff")]
use esp::infer::decoder::train_peft_lora_autodiff_controlled;
use esp::infer::decoder::{
    AutodiffLoraSettings, DecoderDevice, LoraTrainerSettings, PEFT_LORA_NDARRAY_LOADER,
    PeftLoraAdapterLoader, TRAINED_ADAPTER_FORMAT_VERSION, TRAINED_ADAPTER_FORMAT_VERSION_AUTODIFF,
    TrainedLoraAdapter, TrainingCase, ranking_tally, train_peft_lora_controlled,
};
#[cfg(feature = "trainer-gpu")]
use esp::infer::decoder::GpuAdapterFacts;
use esp::infer::{AdapterArtifact, AdapterLoader, AdapterSelection, ModelSession};
use mesh::namespace::BoxFuture;
use mesh::{
    ImplementationId, JobControl, JobNamespaceView, MeshResource, Prepared, ResourceDescriptor,
    ResourceError, ResourceId, ResourceRequirements, VerificationClass,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

pub const TRAINER_RESOURCE: &str = "esp.train.peft-lora/v1";
const TRAINER_IMPLEMENTATION: &str = "esp.train.peft-lora.esp-trainer/v2";
pub const TRAINER_REQUEST_INPUT: &str = "request";

pub const TRAINER_FINITE_DIFFERENCE: &str = "esp-trainer-v0";
pub const TRAINER_AUTODIFF: &str = "esp-trainer-v1-autodiff";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TrainerSettings {
    #[serde(rename = "esp-trainer-v0")]
    FiniteDifference(LoraTrainerSettings),
    #[serde(rename = "esp-trainer-v1-autodiff")]
    Autodiff(AutodiffLoraSettings),
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdapterShape {
    pub rank: u16,
    pub alpha: f32,
    pub target_modules: Vec<String>,
}

#[cfg(not(feature = "trainer-autodiff"))]
fn autodiff_unavailable() -> String {
    format!(
        "this build cannot run the {TRAINER_AUTODIFF} arm: distillery was compiled without \
         the `trainer-autodiff` feature. Rebuild with `--features trainer-autodiff` (or \
         `trainer-autodiff,trainer-gpu`), or post a {TRAINER_FINITE_DIFFERENCE} request."
    )
}

impl TrainerSettings {
    pub fn trainer(&self) -> &'static str {
        match self {
            Self::FiniteDifference(_) => TRAINER_FINITE_DIFFERENCE,
            Self::Autodiff(_) => TRAINER_AUTODIFF,
        }
    }

    pub fn adapter_format_version(&self) -> &'static str {
        match self {
            Self::FiniteDifference(_) => TRAINED_ADAPTER_FORMAT_VERSION,
            Self::Autodiff(_) => TRAINED_ADAPTER_FORMAT_VERSION_AUTODIFF,
        }
    }

    pub fn availability(&self) -> Result<(), String> {
        match self {
            Self::FiniteDifference(_) => Ok(()),
            #[cfg(feature = "trainer-autodiff")]
            Self::Autodiff(_) => Ok(()),
            #[cfg(not(feature = "trainer-autodiff"))]
            Self::Autodiff(_) => Err(autodiff_unavailable()),
        }
    }

    pub fn adapter_shape(&self) -> AdapterShape {
        match self {
            Self::FiniteDifference(settings) => AdapterShape {
                rank: settings.rank,
                alpha: settings.alpha,
                target_modules: vec![settings.target_module.clone()],
            },
            Self::Autodiff(settings) => AdapterShape {
                rank: settings.rank,
                alpha: settings.alpha,
                target_modules: settings.target_modules.clone(),
            },
        }
    }

    pub fn settings_value(&self) -> serde_json::Value {
        match self {
            Self::FiniteDifference(settings) => serde_json::json!(settings),
            Self::Autodiff(settings) => serde_json::json!(settings),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainRequest {
    pub base_model_ref: ManifestId,
    pub tokenizer_ref: ManifestId,
    pub corpus_ref: ManifestId,
    pub adapter_name: String,
    pub prompt_template: String,
    pub metric: EvalMetric,
    pub settings: TrainerSettings,
    pub created_at: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainReceipt {
    pub adapter_manifest_ref: ManifestId,
    pub eval_report_ref: ManifestId,
    pub adapter_blob: ManifestId,
    pub adapter_config_blob: ManifestId,
    pub baseline: EvalTally,
    pub adapter: EvalTally,
}

#[cfg(feature = "trainer-gpu")]
pub fn gpu_trainer_device() -> Result<(DecoderDevice, GpuAdapterFacts), String> {
    let (kind, facts) = esp::infer::decoder::best_gpu()
        .map_err(|error| format!("no discrete or integrated GPU this trainer could run on: {error}"))?;
    Ok((DecoderDevice::wgpu(kind), facts))
}

pub struct TrainerResource<B> {
    descriptor: ResourceDescriptor,
    store: Arc<Mutex<B>>,
    device: DecoderDevice,
    gpu: Option<crate::gpu::GpuAccess>,
}

impl<B> TrainerResource<B> {
    pub fn new(store: Arc<Mutex<B>>, device: DecoderDevice) -> Self {
        Self {
            descriptor: ResourceDescriptor {
                resource: ResourceId::parse(TRAINER_RESOURCE)
                    .expect("trainer resource id is well formed"),
                implementation: ImplementationId::parse(TRAINER_IMPLEMENTATION)
                    .expect("trainer implementation id is well formed"),
                requires: ResourceRequirements::cpu(),
                verification: VerificationClass::ProducerOnly,
            },
            store,
            device,
            gpu: None,
        }
    }

    pub fn with_gpu_access(mut self, gpu: crate::gpu::GpuAccess) -> Self {
        self.descriptor.requires.compute = mesh::spec::ComputeClass::Gpu;
        self.gpu = Some(gpu);
        self
    }
}

fn backend(error: impl std::fmt::Display) -> ResourceError {
    ResourceError::Backend(error.to_string())
}

fn check_training(control: &JobControl) -> Result<(), ResourceError> {
    if control.signal() != mesh::ControlSignal::Continue {
        return Err(mesh::Cancelled.into());
    }
    Ok(())
}

fn load_cases(
    store: &mut dyn Store,
    ids: &[ManifestId],
    partition: &str,
) -> Result<Vec<TrainingCase>, ResourceError> {
    let mut cases = Vec::with_capacity(ids.len());
    for id in ids {
        let blob = pollster::block_on(load_typed::<OpaqueBlob>(store, &mut NoFetcher, *id))
            .map_err(backend)?
            .ok_or_else(|| backend(format!("{partition} case codicil {id} is missing")))?;
        cases.push(
            serde_json::from_slice(&blob.0)
                .map_err(|error| backend(format!("{partition} case codicil {id}: {error}")))?,
        );
    }
    Ok(cases)
}

fn save_artifact<T: eidetic::typed::TypedPayload>(
    store: &mut dyn Store,
    payload: &T,
    created_at: Timestamp,
) -> Result<ManifestId, ResourceError> {
    pollster::block_on(save_typed(
        store,
        payload,
        vec![],
        PrivacyClass::LocalOnly,
        ProvenanceRecord::self_imported(TRAINER_RESOURCE),
        TrustEnvelope::self_asserted(),
        created_at,
    ))
    .map_err(backend)
}

fn run_train_job<B: Store>(
    store: &Mutex<B>,
    device: &DecoderDevice,
    request: &TrainRequest,
    limit: u32,
    control: &JobControl,
) -> Result<TrainReceipt, ResourceError> {
    let mut store = store.blocking_lock();
    let store: &mut B = &mut store;
    let created_at = Timestamp(request.created_at);

    let resolved = pollster::block_on(ModelLibrary::resolve_components(
        store,
        &mut NoFetcher,
        request.base_model_ref,
    ))
    .map_err(backend)?
    .ok_or_else(|| backend("base model manifest is missing"))?;
    if resolved.manifest.tokenizer_blob != request.tokenizer_ref {
        return Err(backend(
            "request tokenizer_ref does not match the base model manifest",
        ));
    }
    let corpus: TrainingCorpus = pollster::block_on(load_training_corpus(
        store,
        &mut NoFetcher,
        request.corpus_ref,
    ))
    .map_err(backend)?
    .ok_or_else(|| backend("training corpus is missing"))?;
    corpus.validate().map_err(backend)?;
    let train_cases = load_cases(store, &corpus.training_source_codicils, "training")?;
    let eval_cases = load_cases(store, &corpus.evaluation_source_codicils, "evaluation")?;
    check_training(control)?;

    let model_id = resolved.manifest.model_id.as_str();
    let components = &resolved.components;
    let trained: TrainedLoraAdapter = match &request.settings {
        TrainerSettings::FiniteDifference(settings) => train_peft_lora_controlled(
            &components.config_bytes,
            &components.tokenizer_bytes,
            &components.weight_bytes,
            model_id,
            &train_cases,
            settings,
            device,
            &mut || {
                check_training(control)
                    .map_err(|error| esp::infer::InferError::Backend(error.to_string()))
            },
        )
        .map_err(|error| {
            check_training(control)
                .err()
                .unwrap_or_else(|| backend(error))
        })?,
        #[cfg(feature = "trainer-autodiff")]
        TrainerSettings::Autodiff(settings) => train_peft_lora_autodiff_controlled(
            &components.config_bytes,
            &components.tokenizer_bytes,
            &components.weight_bytes,
            model_id,
            &train_cases,
            settings,
            device,
            &mut || {
                check_training(control)
                    .map_err(|error| esp::infer::InferError::Backend(error.to_string()))
            },
        )
        .map_err(|error| {
            check_training(control)
                .err()
                .unwrap_or_else(|| backend(error))
        })?,
        #[cfg(not(feature = "trainer-autodiff"))]
        TrainerSettings::Autodiff(_) => return Err(backend(autodiff_unavailable())),
    };
    check_training(control)?;

    let shape = request.settings.adapter_shape();
    let manifest = ModelAdapterManifest {
        name: request.adapter_name.clone(),
        base_model_ref: request.base_model_ref,
        adapter_blob: ManifestId::of_blob(&trained.adapter_safetensors),
        adapter_config_blob: ManifestId::of_blob(&trained.adapter_config_json),
        adapter_format: "peft-lora".into(),
        adapter_format_version: request.settings.adapter_format_version().into(),
        runtime_compat: AdapterRuntimeCompat {
            minimum_capabilities: vec!["peft-lora".into()],
            known_loaders: vec![PEFT_LORA_NDARRAY_LOADER.into()],
            converter_lineage: vec![],
        },
        rank: shape.rank,
        alpha: shape.alpha,
        target_modules: shape.target_modules,
        tokenizer_ref: request.tokenizer_ref,
        prompt_template_hash: Hash::of(request.prompt_template.as_bytes()),
        quantization_assumption: None,
        training_corpus_root: Some(request.corpus_ref),
        training_method: serde_json::json!({
            "trainer": request.settings.trainer(),
            "objective": "next-token cross-entropy",
            "settings": request.settings.settings_value(),
            "inputs": {
                "base_model_ref": request.base_model_ref.to_string(),
                "tokenizer_ref": request.tokenizer_ref.to_string(),
                "corpus_partition": "training_source_codicils",
                "model_id": model_id,
            },
            "outputs": ["adapter_blob", "adapter_config_blob", "eval_report"],
        }),
        eval_results: None,
    };
    let adapter_ref = ManifestId::of_blob(&serde_json::to_vec(&manifest).map_err(backend)?);

    let loader = PeftLoraAdapterLoader::new(
        request.base_model_ref,
        request.tokenizer_ref,
        &components.config_bytes,
        &components.tokenizer_bytes,
        &components.weight_bytes,
        model_id,
        PEFT_LORA_NDARRAY_LOADER,
        device,
    );
    let session = |adapters: Vec<AdapterSelection>| ModelSession {
        base_model_ref: request.base_model_ref,
        model_id: model_id.to_string(),
        tokenizer_ref: request.tokenizer_ref,
        prompt_template_hash: Hash::of(request.prompt_template.as_bytes()),
        quantization: None,
        loader: PEFT_LORA_NDARRAY_LOADER.into(),
        adapters,
    };
    let baseline_session = loader.load_session(session(vec![]), &[]).map_err(backend)?;
    let adapted_session = loader
        .load_session(
            session(vec![AdapterSelection {
                manifest_ref: adapter_ref,
                scale: 1.0,
            }]),
            &[AdapterArtifact {
                manifest_ref: adapter_ref,
                manifest: &manifest,
                config_bytes: &trained.adapter_config_json,
                weight_bytes: &trained.adapter_safetensors,
            }],
        )
        .map_err(backend)?;
    let baseline = ranking_tally(
        baseline_session.provider(),
        &components.tokenizer_bytes,
        &eval_cases,
        limit,
    )
    .map_err(backend)?;
    let adapter = ranking_tally(
        adapted_session.provider(),
        &components.tokenizer_bytes,
        &eval_cases,
        limit,
    )
    .map_err(backend)?;
    check_training(control)?;

    let adapter_blob = save_artifact(store, &OpaqueBlob(trained.adapter_safetensors), created_at)?;
    let adapter_config_blob =
        save_artifact(store, &OpaqueBlob(trained.adapter_config_json), created_at)?;
    if adapter_blob != manifest.adapter_blob || adapter_config_blob != manifest.adapter_config_blob
    {
        return Err(backend(
            "published adapter blob ids diverged from the manifest",
        ));
    }
    let adapter_manifest_ref = save_artifact(store, &manifest, created_at)?;
    if adapter_manifest_ref != adapter_ref {
        return Err(backend(
            "stored adapter manifest id diverged from the evaluated session's ref",
        ));
    }
    let report = EvalReport {
        base_model_ref: request.base_model_ref,
        adapter_ref: adapter_manifest_ref,
        corpus_ref: request.corpus_ref,
        metric: request.metric,
        baseline,
        adapter,
    };
    report
        .validate_for_adapter(adapter_manifest_ref, &manifest)
        .map_err(backend)?;
    let eval_report_ref = save_artifact(store, &report, created_at)?;

    Ok(TrainReceipt {
        adapter_manifest_ref,
        eval_report_ref,
        adapter_blob,
        adapter_config_blob,
        baseline,
        adapter,
    })
}

impl<B: Store + Send + 'static> MeshResource for TrainerResource<B> {
    fn descriptor(&self) -> &ResourceDescriptor {
        &self.descriptor
    }

    fn prepare<'a>(
        &'a self,
        namespace: &'a JobNamespaceView<'a>,
    ) -> BoxFuture<'a, Result<Prepared, ResourceError>> {
        Box::pin(async move {
            let bytes = namespace.read(TRAINER_REQUEST_INPUT).await?;
            let request: TrainRequest = serde_json::from_slice(&bytes).map_err(|error| {
                ResourceError::input(TRAINER_REQUEST_INPUT, format!("request JSON: {error}"))
            })?;
            request
                .settings
                .availability()
                .map_err(|error| ResourceError::input(TRAINER_REQUEST_INPUT, error))?;
            let EvalMetric::RankingAt { limit } = request.metric else {
                return Err(ResourceError::input(
                    TRAINER_REQUEST_INPUT,
                    "this trainer evaluates RankingAt only",
                ));
            };
            if limit == 0 {
                return Err(ResourceError::input(
                    TRAINER_REQUEST_INPUT,
                    "ranking limit must be > 0",
                ));
            }
            Ok(Prepared::new(request))
        })
    }

    fn execute<'a>(
        &'a self,
        prepared: Prepared,
        control: &'a JobControl,
    ) -> BoxFuture<'a, Result<Vec<u8>, ResourceError>> {
        Box::pin(async move {
            check_training(control)?;
            let request = prepared.take::<TrainRequest>()?;
            let EvalMetric::RankingAt { limit } = request.metric else {
                unreachable!("prepare validated the metric");
            };
            let store = Arc::clone(&self.store);
            let device = self.device.clone();
            let control_for_run = control.clone();
            let gpu = self.gpu.clone();
            let receipt = tokio::task::spawn_blocking(move || {
                let _gpu = match gpu {
                    Some(gpu) => Some(
                        gpu.try_background()
                            .ok_or_else(|| backend("GPU reserved for foreground inference"))?,
                    ),
                    None => None,
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_train_job(&store, &device, &request, limit, &control_for_run)
                }))
                .unwrap_or_else(|_| Err(backend("trainer task panicked")));
                device.sync().map_err(backend)?;
                result
            })
            .await
            .map_err(|error| backend(format!("trainer task: {error}")))??;
            serde_json::to_vec(&receipt).map_err(backend)
        })
    }
}

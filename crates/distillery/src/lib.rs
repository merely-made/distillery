#![doc(html_no_source)]
#![warn(missing_docs)]

mod authority;
mod chronicle;
pub mod chronicle_recipe;
pub mod gpu;

#[cfg(feature = "decision")]
pub mod decision;
#[cfg(all(feature = "decision", feature = "inference-gpu", not(target_family = "wasm")))]
pub mod decision_checkpoint;
#[cfg(feature = "flora")]
pub mod flora;
#[cfg(feature = "inference")]
pub mod inference;
pub mod inference_protocol;
#[cfg(feature = "inference-stages")]
pub mod inference_stage;
mod installed;
pub mod mesh_custody;
pub mod mesh_host;
mod presence;
#[cfg(feature = "remote")]
mod remote;
mod resident;
mod surface;
#[cfg(feature = "trainer")]
mod trainer;

pub use authority::{
    BlobCustody, Distillery, DistilleryError, MaintenanceReport, RetentionSettings,
};
pub use chronicle::{
    CHRONICLE_SHELFMARK_ADAPTER, CHRONICLE_SHELFMARK_PROJECTION, CHRONICLE_SHELFMARK_READING,
    ChronicleEndpoint, ChronicleEndpointError, ChronicleObserver, ChronicleRevision,
    ChronicleShelfmarkError, chronicle_shelfmark_input, verify_chronicle_shelfmark,
    verify_chronicle_shelfmark_input,
};
pub use installed::{
    DISTILLERY_MESH_CONTEXT, DISTILLERY_MESH_SALT, DistilleryPaths, InstalledAuthority,
    InstalledError, InstalledSettings, InstalledSettingsError, TransportKey,
    distillery_settings_path,
};
#[cfg(feature = "remote")]
pub use remote::{
    BURN_REMOTE_RESOURCE, RemoteBurnResource, RemoteSessionError, RemoteSessionService,
    RemoteSessionSettings,
};
pub use resident::{
    ResidentAuthority, ResidentError, ResidentReceipt, ResidentSettings, ResidentStorage,
};
pub use transport::BindIps;
pub use surface::{
    DISTILLERY_INSTALLED_CSS, DistilleryInstalledSnapshotV1, DistilleryInstalledSurfaceState,
    DistilleryResidentSnapshotV1, distillery_installed_descriptor, distillery_installed_surface,
    distillery_installed_view,
};
#[cfg(feature = "trainer-gpu")]
pub use trainer::gpu_trainer_device;
#[cfg(feature = "trainer")]
pub use trainer::{
    AdapterShape, TRAINER_AUTODIFF, TRAINER_FINITE_DIFFERENCE, TRAINER_REQUEST_INPUT,
    TRAINER_RESOURCE, TrainReceipt, TrainRequest, TrainerResource, TrainerSettings,
};

#[cfg(feature = "trainer")]
pub use esp::infer::decoder::{DecoderDevice as TrainerDevice, LoraTrainerSettings, TrainingCase};

#[cfg(feature = "trainer")]
pub use esp::infer::decoder::{
    AutodiffLoraSettings, TRAINED_ADAPTER_FORMAT_VERSION_AUTODIFF, TRAINED_PEFT_VERSION_AUTODIFF,
};

#[cfg(feature = "trainer-gpu")]
pub use esp::infer::decoder::{
    DecoderGpuKind as TrainerGpuKind, GpuAdapterFacts, GpuDeviceType, best_gpu, probe_gpu_adapter,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub const STAGE: &str = "pre-alpha";

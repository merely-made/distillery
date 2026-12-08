// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! **Distillery**, the model-works port of the Mere platform.
//!
//! A distillery takes a raw mash and runs it, batch by batch, through stills
//! into something concentrated. This port is that works for models: the
//! harness where a ring of devices runs inference, embedding, and eventually
//! training jobs. It splits in two, in the castellan mold:
//!
//! - an **embeddable half** any host app composes: the job board, lease and
//!   heartbeat tiles, the device roster, retention and device-policy panes,
//!   model-manifest browsing, a minimal streaming console. These views render
//!   what the supervisor reports, never a placebo.
//! - an **authority half** that lives with the device: the supervisor loop
//!   that owns mesh host ticks, device conditions, the resource registry, and
//!   blob custody. It answers to the owner; reclaim always wins.
//!
//! The boundaries are the point:
//!
//! - **Not esp.** The inference/embedding seam crate stays the portable burn
//!   boundary; distillery drives it.
//! - **mere-mesh** owns the portable job grammar and leases. Distillery owns
//!   the host lifecycle and mesh-host runtime that sense devices and supervise
//!   admitted work.
//! - **Not servitor.** Whether an admitted participant may petition at all stays
//!   the gate's office.
//! - **Not turnstone.** The flagship embeds the same views; distillery is the
//!   standalone works.
//!
//! The trainer lane (Distillery-as-trainer, per the geist brief) lands here
//! later, behind its own plan: training is one more job the works runs.
//!
//! [`Distillery`] combines `mere-mesh` with its `mesh_host` runtime. Its D0
//! authority drives the non-blocking supervisor and owns checkpoint/collection.
//! [`ResidentAuthority`] is D1's long-lived process body: it owns persistent
//! collecting storage, the transport shutdown order, configurable tick and
//! maintenance cadence, and an ordered receipt stream. Views remain a later
//! slice; when they arrive they render those receipts rather than reconstructing
//! authority state.

#![doc(html_no_source)]
#![warn(missing_docs)]

mod authority;
mod chronicle;
pub mod chronicle_recipe;
pub mod gpu;

/// One model decision over an esp provider, bound by a JSON Schema.
#[cfg(feature = "decision")]
pub mod decision;
/// Single-file and indexed local checkpoints for decision comparisons.
#[cfg(all(feature = "decision", feature = "inference-gpu", not(target_family = "wasm")))]
pub mod decision_checkpoint;
#[cfg(feature = "flora")]
pub mod flora;
/// The resident inference lane and its `inference.ask` route.
#[cfg(feature = "inference")]
pub mod inference;
/// Decoder-free resident inference wire contract.
pub mod inference_protocol;
/// Lease-bound layer-stage protocol and coordinator composition.
#[cfg(feature = "inference-stages")]
pub mod inference_stage;
mod installed;
/// What a mesh host takes from custody: this device's keys and documents.
pub mod mesh_custody;
/// The mesh host supervisor, shared with Djinn.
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
// The type of `ResidentSettings::bind`, so a consumer can state it without a
// transport dependency of its own.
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

/// The trainer's own vocabulary, re-exported so a composition layer can wire
/// and drive the trainer without naming `esp` — the same courtesy esp already
/// pays `burn`.
///
/// These are not conveniences: [`TrainerResource::new`] takes a
/// [`TrainerDevice`], and [`TrainRequest`] carries a
/// [`LoraTrainerSettings`] and is fed by [`TrainingCase`] codicils, so a host
/// that cannot name them cannot compose the resource or post a job to it.
/// Re-exporting them here keeps the seam where it already is: distillery
/// drives esp, and its consumers drive distillery.
#[cfg(feature = "trainer")]
pub use esp::infer::decoder::{DecoderDevice as TrainerDevice, LoraTrainerSettings, TrainingCase};

/// The v1 arm's half of that vocabulary — under `trainer`, not
/// `trainer-autodiff`.
///
/// [`TrainerSettings::Autodiff`] carries an [`AutodiffLoraSettings`] in every
/// build, so a host that means to post a v1 job, or merely to read one it
/// received, has to be able to name it. The two version constants are what a
/// caller stamps on a manifest it builds itself and what a receipt reader
/// compares against — the FLoRA stacker refuses a round that mixes them with
/// v0's, which is only checkable by a consumer that can name both. None of
/// that needs a trainer, so none of it is behind one.
#[cfg(feature = "trainer")]
pub use esp::infer::decoder::{
    AutodiffLoraSettings, TRAINED_ADAPTER_FORMAT_VERSION_AUTODIFF, TRAINED_PEFT_VERSION_AUTODIFF,
};

/// The GPU half of that vocabulary, under `trainer-gpu`.
///
/// [`gpu_trainer_device`] returns [`GpuAdapterFacts`], and a host that
/// wants to log them, assert on them, or carry them into its own facts has to
/// be able to name the type and its [`GpuDeviceType`]. [`TrainerGpuKind`] is
/// there for a host that means to probe some other class itself rather than
/// take the best-GPU shorthand.
#[cfg(feature = "trainer-gpu")]
pub use esp::infer::decoder::{
    DecoderGpuKind as TrainerGpuKind, GpuAdapterFacts, GpuDeviceType, best_gpu, probe_gpu_adapter,
};

/// Crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Lifecycle stage marker.
pub const STAGE: &str = "pre-alpha";

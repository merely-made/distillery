// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! What the supervisor is configured with: its blob space and device settings.

use std::sync::Arc;

use mesh::{BlobSink, BlobSource, DevicePolicy, HostFacts, LeasePolicy, ResourceRegistry};

use crate::mesh_host::courier::{BlobCourier, NoCourier};
use crate::mesh_host::delivery::DeliverySettings;
use crate::mesh_host::sense::{Clock, ConditionSource};

/// Read and write access to this device's blobs, as one object.
///
/// The accessors are explicit rather than relying on trait upcasting so the
/// crate does not quietly depend on a recent language feature.
pub trait BlobSpace: BlobSource + BlobSink + Send + Sync {
    fn as_source(&self) -> &dyn BlobSource;
    fn as_sink(&self) -> &dyn BlobSink;
}

impl<T: BlobSource + BlobSink + Send + Sync> BlobSpace for T {
    fn as_source(&self) -> &dyn BlobSource {
        self
    }
    fn as_sink(&self) -> &dyn BlobSink {
        self
    }
}

/// Everything the supervisor needs that is not the sync lane itself.
pub struct HostConfig {
    pub registry: ResourceRegistry,
    pub blobs: Arc<dyn BlobSpace>,
    /// How this device gets a job's inputs when it does not already hold them.
    pub courier: Arc<dyn BlobCourier>,
    pub clock: Arc<dyn Clock>,
    pub conditions: Arc<dyn ConditionSource>,
    pub facts: HostFacts,
    pub policy: DevicePolicy,
    pub lease: LeasePolicy,
    /// How often a running fetch looks for an owner reclaim. The courier's own
    /// timeout and retries belong to the courier.
    pub delivery: DeliverySettings,
}

impl HostConfig {
    /// A supervised device: every built-in resource, the wall clock, an idle
    /// machine, and a policy that lends freely. Override the fields a real host
    /// actually knows.
    pub fn supervised(blobs: Arc<dyn BlobSpace>) -> Self {
        Self {
            registry: ResourceRegistry::builtin(),
            blobs,
            // No delivery lane by default: a host wires `TransportCourier` when
            // it has a transport to pull over.
            courier: Arc::new(NoCourier),
            clock: Arc::new(crate::mesh_host::sense::SystemClock),
            conditions: Arc::new(crate::mesh_host::sense::ObservedConditions::spare()),
            facts: HostFacts::cpu(4096),
            policy: DevicePolicy::permissive(),
            lease: LeasePolicy::default(),
            delivery: DeliverySettings::default(),
        }
    }
}

use std::sync::Arc;

use mesh::{BlobSink, BlobSource, DevicePolicy, HostFacts, LeasePolicy, ResourceRegistry};

use crate::mesh_host::courier::{BlobCourier, NoCourier};
use crate::mesh_host::delivery::DeliverySettings;
use crate::mesh_host::sense::{Clock, ConditionSource};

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

pub struct HostConfig {
    pub registry: ResourceRegistry,
    pub blobs: Arc<dyn BlobSpace>,
    pub courier: Arc<dyn BlobCourier>,
    pub clock: Arc<dyn Clock>,
    pub conditions: Arc<dyn ConditionSource>,
    pub facts: HostFacts,
    pub policy: DevicePolicy,
    pub lease: LeasePolicy,
    pub delivery: DeliverySettings,
}

impl HostConfig {
    pub fn supervised(blobs: Arc<dyn BlobSpace>) -> Self {
        Self {
            registry: ResourceRegistry::builtin(),
            blobs,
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

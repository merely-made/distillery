pub mod delayed;
pub mod legacy;
pub mod lexical;
pub mod lexical_codec;

use std::sync::Arc;

pub use delayed::DelayedResource;
pub use legacy::{Blake3Resource, EchoResource};
pub use lexical::LexicalEmbedResource;
pub use lexical_codec::{CodecError, LexicalBatch, LexicalVectors};

use crate::ident::ResourceId;
use crate::registry::{RegistryError, ResourceRegistry};
use crate::wire::JobKind;

pub fn legacy_resource_id(kind: JobKind) -> ResourceId {
    let raw = match kind {
        JobKind::Echo => "mesh.echo/v1",
        JobKind::Blake3 => "mesh.blake3/v1",
    };
    ResourceId::parse(raw).expect("built-in resource id is well formed")
}

pub fn register_builtin(registry: &mut ResourceRegistry) -> Result<(), RegistryError> {
    registry.register(Arc::new(EchoResource::new()))?;
    registry.register(Arc::new(Blake3Resource::new()))?;
    registry.register(Arc::new(LexicalEmbedResource::new()))?;
    registry.register(Arc::new(DelayedResource::default()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_builtin_registers_under_the_id_it_declares() {
        let registry = ResourceRegistry::builtin();
        assert_eq!(registry.len(), 4);
        for id in registry.resources() {
            let adapter = registry.get(id).expect("keyed by its own id");
            assert_eq!(&adapter.descriptor().resource, id);
            assert!(adapter.descriptor().implementation.validate().is_ok());
        }
        assert!(registry.get(&legacy_resource_id(JobKind::Echo)).is_some());
        assert!(registry.get(&legacy_resource_id(JobKind::Blake3)).is_some());
    }
}

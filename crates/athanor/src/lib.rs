#[cfg(feature = "workshop-destination")]
pub(crate) type GraphSession<B> = pandect::GraphSession<B, kernel::graph::Graph>;
#[cfg(all(test, feature = "workshop-destination"))]
pub(crate) type MereSessions<B> = pandect::MereSessions<B, kernel::graph::Graph>;

#[cfg(feature = "workshop")]
pub mod alembic;
#[cfg(feature = "decision")]
pub mod decision;
#[cfg(feature = "workshop-model")]
mod decision_model;
#[cfg(feature = "route")]
pub mod route;
#[cfg(feature = "workshop")]
pub mod workshop;
#[cfg(feature = "workshop")]
pub mod workshop_seal;

#[cfg(all(feature = "workshop-worker", not(target_arch = "wasm32")))]
pub mod workshop_driver;

#[cfg(feature = "workshop-destination")]
pub mod workshop_destination;

#[cfg(all(feature = "workshop-destination", feature = "workshop-sealed"))]
pub mod workshop_sealed_destination;

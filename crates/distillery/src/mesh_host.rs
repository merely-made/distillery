pub mod courier;
pub mod app;
pub mod carrier;
pub mod config;
pub mod deliver;
pub mod delivery;
pub mod discovery;
mod earned;
pub mod host;
pub mod inflight;
pub mod runs;
pub mod sense;
pub mod settings;
pub mod step;

pub use courier::{
    BlobCourier, CourierError, NoCourier, TransportBlobSpace, TransportCourier,
};
pub use deliver::{PIECES_INPUT, deliver_inputs};
pub use delivery::{Delivery, DeliveryLog, DeliveryOutcome, DeliverySettings, FetchReport};
pub use host::{BlobSpace, HostConfig, HostError, MeshHost, Step};
pub use inflight::{RunOutcome, still_held};
pub use sense::{Clock, ConditionSource, ManualClock, ObservedConditions, SystemClock};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub const STAGE: &str = "pre-alpha";

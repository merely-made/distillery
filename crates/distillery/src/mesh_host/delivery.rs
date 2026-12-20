use std::sync::{Arc, Mutex};
use std::time::Duration;

use mesh::{BlobRef, JobId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeliverySettings {
    pub timeout: Duration,
    pub retries: u32,
    pub retry_wait: Duration,
    pub cancel_poll: Duration,
}

impl Default for DeliverySettings {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(600),
            retries: 3,
            retry_wait: Duration::from_secs(2),
            cancel_poll: Duration::from_millis(250),
        }
    }
}

impl DeliverySettings {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.timeout.is_zero() || self.cancel_poll.is_zero() {
            return Err("delivery timeout and cancel poll must be greater than zero");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FetchReport {
    pub served_by: Option<[u8; 32]>,
    pub attempts: u32,
    pub last_error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeliveryOutcome {
    Held,
    Delivered { from: [u8; 32], attempts: u32 },
    Failed {
        attempts: u32,
        reason: Option<String>,
    },
    Cancelled { attempts: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Delivery {
    pub job: JobId,
    pub blob: BlobRef,
    pub outcome: DeliveryOutcome,
    pub elapsed_ms: u64,
}

#[derive(Clone, Debug, Default)]
pub struct DeliveryLog(Arc<Mutex<Vec<Delivery>>>);

impl DeliveryLog {
    pub fn push(&self, delivery: Delivery) {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(delivery);
    }

    pub fn drain(&self) -> Vec<Delivery> {
        std::mem::take(
            &mut *self
                .0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        )
    }
}

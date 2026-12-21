use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use mesh::DeviceConditions;

pub trait Clock: Send + Sync {
    fn now_ms(&self) -> u64;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }
}

#[derive(Debug, Default)]
pub struct ManualClock {
    now_ms: AtomicU64,
}

impl ManualClock {
    pub fn at(now_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(now_ms),
        }
    }

    pub fn set(&self, now_ms: u64) {
        self.now_ms.store(now_ms, Ordering::SeqCst);
    }

    pub fn advance(&self, by_ms: u64) {
        self.now_ms.fetch_add(by_ms, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now_ms(&self) -> u64 {
        self.now_ms.load(Ordering::SeqCst)
    }
}

pub trait ConditionSource: Send + Sync {
    fn conditions(&self) -> DeviceConditions;
}

#[derive(Debug)]
pub struct ObservedConditions {
    current: Mutex<DeviceConditions>,
}

impl ObservedConditions {
    pub fn new(conditions: DeviceConditions) -> Self {
        Self {
            current: Mutex::new(conditions),
        }
    }

    pub fn spare() -> Self {
        Self::new(DeviceConditions::spare())
    }

    pub fn set(&self, conditions: DeviceConditions) {
        *self.current.lock().expect("conditions lock") = conditions;
    }

    pub fn in_use(&self) {
        let mut current = self.current.lock().expect("conditions lock");
        current.idle_ms = 0;
    }
}

impl Default for ObservedConditions {
    fn default() -> Self {
        Self::spare()
    }
}

impl ConditionSource for ObservedConditions {
    fn conditions(&self) -> DeviceConditions {
        *self.current.lock().expect("conditions lock")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manual_clock_moves_only_when_told() {
        let clock = ManualClock::at(1_000);
        assert_eq!(clock.now_ms(), 1_000);
        clock.advance(500);
        assert_eq!(clock.now_ms(), 1_500);
        clock.set(9);
        assert_eq!(clock.now_ms(), 9);
    }

    #[test]
    fn the_system_clock_is_after_the_epoch() {
        assert!(SystemClock.now_ms() > 1_700_000_000_000);
    }

    #[test]
    fn observed_conditions_are_replaceable_under_a_shared_reference() {
        let conditions = ObservedConditions::spare();
        assert!(conditions.conditions().idle_ms > 0);
        conditions.in_use();
        assert_eq!(conditions.conditions().idle_ms, 0);
    }
}

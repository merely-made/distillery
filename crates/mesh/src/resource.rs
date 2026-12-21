use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use crate::ident::{ImplementationId, ResourceId};
use crate::lease::{LeaseActivity, LeaseProgress};
use crate::namespace::{BoxFuture, JobNamespaceView, NamespaceError};
use crate::spec::{ResourceRequirements, VerificationClass};
use crate::{JobId, LeaseId};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceDescriptor {
    pub resource: ResourceId,
    pub implementation: ImplementationId,
    pub requires: ResourceRequirements,
    pub verification: VerificationClass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunContext {
    pub job: JobId,
    pub lease: Option<LeaseId>,
}

pub struct Prepared(Box<dyn Any + Send>);

impl Prepared {
    pub fn new<T: Any + Send>(value: T) -> Self {
        Self(Box::new(value))
    }

    pub fn take<T: Any + Send>(self) -> Result<T, ResourceError> {
        self.0
            .downcast::<T>()
            .map(|boxed| *boxed)
            .map_err(|_| ResourceError::PreparedTypeMismatch)
    }
}

impl std::fmt::Debug for Prepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Prepared(..)")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ControlSignal {
    Continue,
    Checkpoint,
    Cancel,
}

#[derive(Debug)]
struct ControlState {
    signal: AtomicU8,
    done: AtomicU64,
    total: AtomicU64,
    checkpoint_held: AtomicBool,
    activity: AtomicU8,
}

impl ControlState {
    fn escalate(&self, to: u8) {
        self.signal.fetch_max(to, Ordering::SeqCst);
    }

    fn signal(&self) -> ControlSignal {
        match self.signal.load(Ordering::SeqCst) {
            0 => ControlSignal::Continue,
            1 => ControlSignal::Checkpoint,
            _ => ControlSignal::Cancel,
        }
    }

    fn progress(&self) -> LeaseProgress {
        LeaseProgress {
            done: self.done.load(Ordering::SeqCst),
            total: self.total.load(Ordering::SeqCst),
            checkpoint_held: self.checkpoint_held.load(Ordering::SeqCst),
            activity: match self.activity.load(Ordering::SeqCst) {
                0 => LeaseActivity::Fetching,
                1 => LeaseActivity::Preparing,
                3 => LeaseActivity::Checkpointing,
                _ => LeaseActivity::Running,
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct JobControlHandle {
    state: Arc<ControlState>,
}

impl JobControlHandle {
    pub fn cancel(&self) {
        self.state.escalate(2);
    }

    pub fn request_checkpoint(&self) {
        self.state.escalate(1);
    }

    pub fn signal(&self) -> ControlSignal {
        self.state.signal()
    }

    pub fn progress(&self) -> LeaseProgress {
        self.state.progress()
    }
}

#[derive(Clone, Debug)]
pub struct JobControl {
    state: Arc<ControlState>,
}

impl JobControl {
    pub fn new() -> (JobControlHandle, Self) {
        let state = Arc::new(ControlState {
            signal: AtomicU8::new(0),
            done: AtomicU64::new(0),
            total: AtomicU64::new(0),
            checkpoint_held: AtomicBool::new(false),
            activity: AtomicU8::new(2),
        });
        (
            JobControlHandle {
                state: state.clone(),
            },
            Self { state },
        )
    }

    pub fn signal(&self) -> ControlSignal {
        self.state.signal()
    }

    pub fn is_cancelled(&self) -> bool {
        self.signal() == ControlSignal::Cancel
    }

    pub fn check(&self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            return Err(Cancelled);
        }
        Ok(())
    }

    pub fn report(&self, done: u64, total: u64) {
        self.state.done.store(done, Ordering::SeqCst);
        self.state.total.store(total, Ordering::SeqCst);
    }

    pub fn set_activity(&self, activity: LeaseActivity) {
        let code = match activity {
            LeaseActivity::Fetching => 0,
            LeaseActivity::Preparing => 1,
            LeaseActivity::Running => 2,
            LeaseActivity::Checkpointing => 3,
        };
        self.state.activity.store(code, Ordering::SeqCst);
    }

    pub fn hold_checkpoint(&self, held: bool) {
        self.state.checkpoint_held.store(held, Ordering::SeqCst);
    }

    pub fn progress(&self) -> LeaseProgress {
        self.state.progress()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("job was cancelled")]
pub struct Cancelled;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("job stopped at checkpoint {completed_units}/{total_units}")]
pub struct Checkpoint {
    pub completed_units: u64,
    pub total_units: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ResourceError {
    #[error(transparent)]
    Namespace(#[from] NamespaceError),
    #[error("input {name:?} is not valid for this resource: {reason}")]
    Input { name: String, reason: String },
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
    #[error(transparent)]
    Checkpointed(#[from] Checkpoint),
    #[error("resource backend: {0}")]
    Backend(String),
    #[error("adapter's prepared state does not match its execute half")]
    PreparedTypeMismatch,
}

impl ResourceError {
    pub fn input(name: &str, reason: impl Into<String>) -> Self {
        Self::Input {
            name: name.to_string(),
            reason: reason.into(),
        }
    }
}

pub trait MeshResource: Send + Sync {
    fn descriptor(&self) -> &ResourceDescriptor;

    fn available_for(&self, _job: &crate::board::Job) -> bool {
        true
    }

    fn prepare<'a>(
        &'a self,
        namespace: &'a JobNamespaceView<'a>,
    ) -> BoxFuture<'a, Result<Prepared, ResourceError>>;

    fn execute<'a>(
        &'a self,
        prepared: Prepared,
        control: &'a JobControl,
    ) -> BoxFuture<'a, Result<Vec<u8>, ResourceError>>;

    fn execute_for<'a>(
        &'a self,
        prepared: Prepared,
        control: &'a JobControl,
        _context: RunContext,
    ) -> BoxFuture<'a, Result<Vec<u8>, ResourceError>> {
        self.execute(prepared, control)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_round_trips_its_own_type_and_refuses_another() {
        let prepared = Prepared::new(vec![1u8, 2, 3]);
        assert_eq!(prepared.take::<Vec<u8>>().unwrap(), vec![1, 2, 3]);
        let prepared = Prepared::new(7u32);
        assert_eq!(
            prepared.take::<String>().unwrap_err(),
            ResourceError::PreparedTypeMismatch
        );
    }

    #[test]
    fn cancellation_is_visible_to_the_run_and_only_the_host_sets_it() {
        let (handle, control) = JobControl::new();
        assert!(control.check().is_ok());
        assert!(!control.is_cancelled());
        handle.cancel();
        assert!(control.is_cancelled());
        assert_eq!(control.check(), Err(Cancelled));
        assert!(control.clone().is_cancelled());
    }

    #[test]
    fn signals_escalate_and_never_walk_back() {
        let (handle, control) = JobControl::new();
        assert_eq!(control.signal(), ControlSignal::Continue);
        handle.request_checkpoint();
        assert_eq!(control.signal(), ControlSignal::Checkpoint);
        assert!(
            control.check().is_ok(),
            "a checkpoint request is not a cancellation"
        );
        handle.cancel();
        assert_eq!(control.signal(), ControlSignal::Cancel);
        handle.request_checkpoint();
        assert_eq!(
            control.signal(),
            ControlSignal::Cancel,
            "a late checkpoint request cannot un-cancel a run"
        );
    }

    #[test]
    fn the_run_reports_progress_the_host_can_heartbeat() {
        let (handle, control) = JobControl::new();
        assert_eq!(handle.progress(), LeaseProgress::default());
        control.report(3, 10);
        control.hold_checkpoint(true);
        assert_eq!(
            handle.progress(),
            LeaseProgress {
                done: 3,
                total: 10,
                checkpoint_held: true,
                activity: LeaseActivity::Running,
            }
        );
    }

    #[test]
    fn dropping_the_handle_does_not_cancel_the_run() {
        let (handle, control) = JobControl::new();
        drop(handle);
        assert!(control.check().is_ok());
    }
}

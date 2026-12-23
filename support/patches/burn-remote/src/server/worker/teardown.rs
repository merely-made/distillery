//! Mere: what a session's close waits for and reports, so an owner's reclaim is acknowledged only
//! once the session's memory is back.

use burn_backend::tensor::Device;
use burn_ir::IrBackend;

use crate::shared::SessionId;

/// Collects the steps of a close that failed, logging each and reporting the first.
pub struct TeardownReport {
    session_id: SessionId,
    failure: Option<String>,
}

impl TeardownReport {
    pub fn new(session_id: SessionId) -> Self {
        Self {
            session_id,
            failure: None,
        }
    }

    pub fn record<E: std::fmt::Debug>(&mut self, step: &str, outcome: Result<(), E>) {
        if let Err(err) = outcome {
            let failure = format!("{step} at session {} close failed: {err:?}", self.session_id);
            log::warn!("{failure}");
            self.failure.get_or_insert(failure);
        }
    }

    pub fn finish(self) -> Result<(), String> {
        self.failure.map_or(Ok(()), Err)
    }
}

/// Waits for the frees a session's release issued, which complete asynchronously.
pub fn sync_released<B: IrBackend>(
    session_id: SessionId,
    device: &Device<B>,
) -> Result<(), String> {
    #[cfg(test)]
    if teardown_fault::armed(session_id) {
        return Err("injected teardown sync failure".into());
    }
    #[cfg(not(test))]
    let _ = session_id;
    B::sync(device).map_err(|err| format!("{err:?}"))
}

/// Test-only fault injection for [`sync_released`], keyed by session so parallel tests don't
/// interfere. Compiled only into this crate's own unit tests.
#[cfg(test)]
pub(crate) mod teardown_fault {
    use std::collections::HashSet;
    use std::sync::Mutex;

    use crate::shared::SessionId;

    static ARMED: Mutex<Option<HashSet<SessionId>>> = Mutex::new(None);

    pub(crate) fn arm(session_id: SessionId) {
        ARMED
            .lock()
            .expect("teardown fault registry")
            .get_or_insert_with(HashSet::new)
            .insert(session_id);
    }

    pub(crate) fn armed(session_id: SessionId) -> bool {
        ARMED
            .lock()
            .expect("teardown fault registry")
            .as_ref()
            .is_some_and(|armed| armed.contains(&session_id))
    }
}

use super::*;

impl<B: Backend + Clone + Send + Sync + 'static> PersonaRunJournal<B> {
    pub fn rejudge(&self) {
        if let Some(joined) = self.joined.lock().unwrap().as_ref() {
            joined.rejudge();
        }
    }

    pub fn follower(self: &Arc<Self>) -> impl Fn() -> bool + Send + Sync + 'static {
        let journal = Arc::downgrade(self);
        move || {
            journal.upgrade().is_some_and(|journal| {
                journal.rejudge();
                true
            })
        }
    }
}

pub(super) async fn directory_changed(changes: &mut Option<tokio::sync::watch::Receiver<u64>>) {
    if let Some(receiver) = changes
        && receiver.changed().await.is_ok()
    {
        return;
    }
    std::future::pending().await
}

use std::sync::{Arc, Mutex, PoisonError};

type Follower = Box<dyn Fn() -> bool + Send + Sync>;

#[derive(Clone, Default)]
pub(crate) struct Followers(Arc<Mutex<Vec<Follower>>>);

impl Followers {
    pub(crate) fn add(&self, follower: impl Fn() -> bool + Send + Sync + 'static) {
        self.list().push(Box::new(follower));
    }

    pub(crate) fn tell(&self) {
        self.list().retain(|follower| follower());
    }

    fn list(&self) -> std::sync::MutexGuard<'_, Vec<Follower>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

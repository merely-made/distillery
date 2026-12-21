use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

#[derive(Default)]
struct State {
    foreground: usize,
    occupied: bool,
}

#[derive(Default)]
struct Inner {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Clone, Default)]
pub struct GpuAccess(Arc<Inner>);

impl GpuAccess {
    pub fn is_occupied(&self) -> bool {
        self.0.state.lock().unwrap().occupied
    }

    pub fn foreground_requested(&self) -> bool {
        self.0.state.lock().unwrap().foreground != 0
    }

    pub fn request(&self) -> GpuRequest {
        self.0.state.lock().unwrap().foreground += 1;
        GpuRequest {
            access: self.clone(),
        }
    }

    pub fn try_background(&self) -> Option<GpuGuard> {
        let mut state = self.0.state.lock().unwrap();
        if state.foreground != 0 || state.occupied {
            return None;
        }
        state.occupied = true;
        Some(GpuGuard {
            access: self.clone(),
            foreground: false,
        })
    }
}

pub struct GpuRequest {
    access: GpuAccess,
}

impl GpuRequest {
    pub fn acquire(&self, cancelled: &mut dyn FnMut() -> bool) -> Option<GpuGuard> {
        loop {
            if cancelled() {
                return None;
            }
            let mut state = self.access.0.state.lock().unwrap();
            if !state.occupied {
                state.occupied = true;
                state.foreground += 1;
                return Some(GpuGuard {
                    access: self.access.clone(),
                    foreground: true,
                });
            }
            let _wait = self
                .access
                .0
                .changed
                .wait_timeout(state, Duration::from_millis(20))
                .unwrap();
        }
    }
}

impl Drop for GpuRequest {
    fn drop(&mut self) {
        self.access.0.state.lock().unwrap().foreground -= 1;
        self.access.0.changed.notify_all();
    }
}

pub struct GpuGuard {
    access: GpuAccess,
    foreground: bool,
}

impl Drop for GpuGuard {
    fn drop(&mut self) {
        let mut state = self.access.0.state.lock().unwrap();
        state.occupied = false;
        if self.foreground {
            state.foreground -= 1;
        }
        self.access.0.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priority_cancellation_and_release_follow_the_worker() {
        let access = GpuAccess::default();
        let background = access.try_background().unwrap();
        assert!(access.is_occupied());
        let request = access.request();
        assert!(access.foreground_requested());
        assert!(access.try_background().is_none());
        assert!(request.acquire(&mut || true).is_none());
        drop(request);
        assert!(!access.foreground_requested());
        assert!(access.try_background().is_none());
        drop(background);
        assert!(!access.is_occupied());
        let request = access.request();
        let guard = request.acquire(&mut || false).unwrap();
        assert!(access.try_background().is_none());
        drop(guard);
        assert!(access.try_background().is_none());
        drop(request);
        assert!(access.try_background().is_some());
    }
    #[test]
    fn a_waiter_cancels_without_releasing_a_detached_workers_guard() {
        let access = GpuAccess::default();
        let guard = access.try_background().unwrap();
        let (release, held) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _guard = guard;
            let _ = held.recv();
        });
        let request = access.request();
        let mut polls = 0;
        assert!(
            request
                .acquire(&mut || {
                    polls += 1;
                    polls == 3
                })
                .is_none()
        );
        assert_eq!(polls, 3);
        drop(request);
        assert!(!access.foreground_requested());
        assert!(access.try_background().is_none());
        release.send(()).unwrap();
        for _ in 0..100 {
            if access.try_background().is_some() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("worker did not release the GPU");
    }
}

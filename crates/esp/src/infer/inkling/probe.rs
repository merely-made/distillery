use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

use burn::tensor::Device;

#[derive(Clone, Copy, Debug)]
pub enum Cat {
    Embed,
    Other,
    Attention,
    Widen,
    Router,
    TopK,
    Masks,
    Lookup,
    MissRead,
    MissBuild,
    MissUpload,
    ExpertMul,
    Scores,
}

const N: usize = 13;
const NAMES: [&str; N] = [
    "embed", "other", "attention", "widen", "router", "topk", "masks", "lookup", "miss_read", "miss_build",
    "miss_upload", "expert_mul", "scores",
];

struct Totals {
    on: AtomicBool,
    sync: AtomicBool,
    nanos: [AtomicU64; N],
    count: [AtomicU64; N],
    hits: AtomicU64,
    misses: AtomicU64,
    host_hits: AtomicU64,
    widened: AtomicU64,
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static TOTALS: Totals = Totals {
    on: AtomicBool::new(false),
    sync: AtomicBool::new(false),
    nanos: [ZERO; N],
    count: [ZERO; N],
    hits: ZERO,
    misses: ZERO,
    host_hits: ZERO,
    widened: ZERO,
};
static DEVICE: Mutex<Option<Device>> = Mutex::new(None);
static TOUCHED: Mutex<BTreeSet<(usize, usize)>> = Mutex::new(BTreeSet::new());

thread_local! {
    static OPEN: RefCell<Vec<(Cat, Instant)>> = const { RefCell::new(Vec::new()) };
}

pub fn enable(device: &Device, sync: bool) {
    *DEVICE.lock().unwrap() = Some(device.clone());
    TOTALS.sync.store(sync, Relaxed);
    TOTALS.on.store(true, Relaxed);
}

pub fn disable() {
    TOTALS.on.store(false, Relaxed);
}

pub fn reset() {
    for index in 0..N {
        TOTALS.nanos[index].store(0, Relaxed);
        TOTALS.count[index].store(0, Relaxed);
    }
    TOTALS.hits.store(0, Relaxed);
    TOTALS.misses.store(0, Relaxed);
    TOTALS.host_hits.store(0, Relaxed);
    TOTALS.widened.store(0, Relaxed);
}

pub fn snapshot() -> Vec<(&'static str, u64, f64)> {
    (0..N)
        .map(|index| (NAMES[index], TOTALS.count[index].load(Relaxed), TOTALS.nanos[index].load(Relaxed) as f64 * 1e-9))
        .collect()
}

pub fn hits_and_misses() -> (u64, u64) {
    (TOTALS.hits.load(Relaxed), TOTALS.misses.load(Relaxed))
}

pub fn tiers() -> (u64, u64, u64) {
    let (hits, misses) = hits_and_misses();
    let host = TOTALS.host_hits.load(Relaxed);
    (hits, host, misses.saturating_sub(host))
}

pub fn widened_values() -> u64 {
    TOTALS.widened.load(Relaxed)
}

pub fn distinct_experts() -> usize {
    TOUCHED.lock().unwrap().len()
}

pub(super) fn used(layer: usize, expert: usize, hit: bool) {
    if TOTALS.on.load(Relaxed) {
        TOUCHED.lock().unwrap().insert((layer, expert));
        (if hit { &TOTALS.hits } else { &TOTALS.misses }).fetch_add(1, Relaxed);
    }
}

pub(super) fn host_hit() {
    if TOTALS.on.load(Relaxed) {
        TOTALS.host_hits.fetch_add(1, Relaxed);
    }
}

pub(super) fn widened(values: usize) {
    if TOTALS.on.load(Relaxed) {
        TOTALS.widened.fetch_add(values as u64, Relaxed);
    }
}

fn settle() {
    if TOTALS.sync.load(Relaxed) {
        if let Some(device) = DEVICE.lock().unwrap().as_ref() {
            device.sync().expect("device sync");
        }
    }
}

fn charge(cat: Cat, from: Instant, now: Instant) {
    TOTALS.nanos[cat as usize].fetch_add(now.duration_since(from).as_nanos() as u64, Relaxed);
}

pub(super) struct Span(bool);

pub(super) fn span(cat: Cat) -> Span {
    if !TOTALS.on.load(Relaxed) {
        return Span(false);
    }
    settle();
    let now = Instant::now();
    TOTALS.count[cat as usize].fetch_add(1, Relaxed);
    OPEN.with(|open| {
        let mut open = open.borrow_mut();
        if let Some((parent, since)) = open.last() {
            charge(*parent, *since, now);
        }
        open.push((cat, now));
    });
    Span(true)
}

impl Drop for Span {
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        settle();
        let now = Instant::now();
        OPEN.with(|open| {
            let mut open = open.borrow_mut();
            if let Some((cat, since)) = open.pop() {
                charge(cat, since, now);
            }
            if let Some(parent) = open.last_mut() {
                parent.1 = now;
            }
        });
    }
}

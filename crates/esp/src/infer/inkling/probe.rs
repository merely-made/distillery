// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Optional timing of the body, for a test to read. Off, a span costs one
//! relaxed atomic load. On, each category keeps a count and the seconds spent
//! in it with nested spans taken out of their parent, so the categories add up
//! to the time inside the outermost span. With `sync` set, the device is
//! synchronised at the start and end of every span, so lazily queued work is
//! charged to the span that queued it; that sync costs time of its own, so
//! compare a total with and without it.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

use burn::tensor::Device;

/// What a span's time is charged to.
#[derive(Clone, Copy, Debug)]
pub enum Cat {
    /// Embedding lookup on the host, and the read-back of the ids.
    Embed,
    /// Work in the forward pass outside every other category.
    Other,
    Attention,
    /// A half-float weight cast to f32 (one per call).
    Widen,
    /// Router multiply and the read-back of its scores.
    Router,
    /// Top-k choice and routing tables on the host.
    TopK,
    /// Attention masks built on the host and uploaded.
    Masks,
    /// The expert cache's lookup, eviction and bookkeeping (one per use).
    Lookup,
    /// A miss: the file's bytes read (one per miss).
    MissRead,
    /// A file miss: the bytes laid into Burn's packed layout (direct build).
    MissBuild,
    /// A device miss: upload to the device (from the host tier or a build).
    MissUpload,
    /// Expert multiplies, row gathers and scatter-adds.
    ExpertMul,
    /// The unembed, its columns widened apart.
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

/// Turn timing on for `device`, with a device sync at each span edge when
/// `sync` is set.
pub fn enable(device: &Device, sync: bool) {
    *DEVICE.lock().unwrap() = Some(device.clone());
    TOTALS.sync.store(sync, Relaxed);
    TOTALS.on.store(true, Relaxed);
}

pub fn disable() {
    TOTALS.on.store(false, Relaxed);
}

/// Zero the totals (not the set of experts touched).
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

/// `(name, count, seconds)` for every category.
pub fn snapshot() -> Vec<(&'static str, u64, f64)> {
    (0..N)
        .map(|index| (NAMES[index], TOTALS.count[index].load(Relaxed), TOTALS.nanos[index].load(Relaxed) as f64 * 1e-9))
        .collect()
}

/// Expert uses served from the cache and not, since the last reset.
pub fn hits_and_misses() -> (u64, u64) {
    (TOTALS.hits.load(Relaxed), TOTALS.misses.load(Relaxed))
}

/// Expert uses since the last reset as `(device hits, host hits, file
/// misses)`: a device miss is a host hit or a file miss.
pub fn tiers() -> (u64, u64, u64) {
    let (hits, misses) = hits_and_misses();
    let host = TOTALS.host_hits.load(Relaxed);
    (hits, host, misses.saturating_sub(host))
}

/// Values cast from half floats to f32 since the last reset.
pub fn widened_values() -> u64 {
    TOTALS.widened.load(Relaxed)
}

/// How many distinct `(layer, expert)` pairs have been asked for.
pub fn distinct_experts() -> usize {
    TOUCHED.lock().unwrap().len()
}

pub(super) fn used(layer: usize, expert: usize, hit: bool) {
    if TOTALS.on.load(Relaxed) {
        TOUCHED.lock().unwrap().insert((layer, expert));
        (if hit { &TOTALS.hits } else { &TOTALS.misses }).fetch_add(1, Relaxed);
    }
}

/// A device miss the host tier served.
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

/// A running span; its time is charged when it drops.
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

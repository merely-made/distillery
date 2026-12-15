// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

use super::*;

#[test]
fn deadline_cancels_an_in_flight_turn_and_reopens_exhausted() {
    pollster::block_on(async {
        let store = MemoryBackend::new();
        let time = AtomicU64::new(1);
        let clock = || time.load(Ordering::SeqCst);
        let (entered, turn_started) = mpsc::channel();
        let (release, can_exit) = mpsc::channel();
        let blocking = Arc::new(Blocking {
            entered: Mutex::new(entered),
            saw_cancel: AtomicBool::new(false),
            release: Some(Mutex::new(can_exit)),
        });
        let (mut host, wake) = rig(&store, blocking.clone(), 64);
        host.open(SUBJECT).await.unwrap();
        host.begin(inputs(), &Granted, &clock, &|_| true)
            .await
            .unwrap();
        next(&mut host, &wake, &clock).await.unwrap();
        turn_started.recv_timeout(WAIT).expect("the turn starts");

        time.store(1 + LIMITS.elapsed_ms, Ordering::SeqCst);
        let exhausted = host
            .poll(&Granted, &clock, &|_| true)
            .await
            .unwrap()
            .expect("the host receives the terminal view");
        assert_eq!(exhausted.phase, RunStatus::BudgetExhausted);
        assert!(host.busy(), "the owner retains the worker until it exits");
        release.send(()).unwrap();
        next(&mut host, &wake, &clock).await.unwrap();
        assert!(blocking.saw_cancel.load(Ordering::SeqCst));
        assert!(!host.busy());
        drop(host);

        let counted = Counted::new([Ok(brief(&[0, 1]))]);
        let (mut reopened, _) = rig(&store, counted.clone(), 64);
        let view = reopened.recover(&Granted, &clock).await.unwrap();
        assert_eq!(view.phase, RunStatus::BudgetExhausted);
        assert!(view.proposal.is_none() && view.turns.is_empty());
        assert!(!reopened.busy());
        assert_eq!(counted.calls(), 0);
    });
}

#[test]
fn deadline_wakes_an_idle_host_and_stops_its_worker() {
    pollster::block_on(async {
        let store = MemoryBackend::new();
        let samples = AtomicUsize::new(0);
        let clock = || {
            if samples.fetch_add(1, Ordering::SeqCst) == 0 {
                1
            } else {
                1 + LIMITS.elapsed_ms - 750
            }
        };
        let (entered, turn_started) = mpsc::channel();
        let blocking = Arc::new(Blocking {
            entered: Mutex::new(entered),
            saw_cancel: AtomicBool::new(false),
            release: None,
        });
        let (mut host, wake) = rig(&store, blocking.clone(), 64);
        host.open(SUBJECT).await.unwrap();
        host.begin(inputs(), &Granted, &clock, &|_| true)
            .await
            .unwrap();
        wake.recv_timeout(WAIT)
            .expect("the initial step wakes the host");
        next(&mut host, &wake, &clock).await.unwrap();
        turn_started.recv_timeout(WAIT).expect("the turn starts");

        // The injected wall clock stays below the deadline and the host is
        // asleep. Only the monotonic alarm can request cancellation and wake it.
        wake.recv_timeout(WAIT).expect("the deadline wakes the host");
        let observed = Instant::now();
        while !blocking.saw_cancel.load(Ordering::SeqCst) && observed.elapsed() < WAIT {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(blocking.saw_cancel.load(Ordering::SeqCst));
        let exhausted = host
            .poll(&Granted, &clock, &|_| true)
            .await
            .unwrap()
            .expect("the host receives the terminal view");
        assert_eq!(exhausted.phase, RunStatus::BudgetExhausted);
        let view = host.refresh().await.unwrap();
        assert_eq!(view.phase, RunStatus::BudgetExhausted);
        assert_eq!(view.usage.elapsed_ms, LIMITS.elapsed_ms);
    });
}

#[cfg(feature = "workshop-model-gpu")]
#[test]
#[ignore = "requires the pinned Qwen3-0.6B checkpoint (ESP_QWEN3_DIR) and a discrete or integrated GPU"]
fn real_model_observes_deadline_cancellation_and_reopens_exhausted() {
    struct Witness {
        model: distillery::decision::ModelDecider,
        in_decoder: Mutex<mpsc::Sender<()>>,
        calls: AtomicUsize,
        interrupted: AtomicBool,
    }

    impl DecisionDriver for Witness {
        fn decide(&self, turn: &Turn<'_>) -> Result<Decision, DecisionError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let probes = AtomicUsize::new(0);
            let stopped = || {
                let probe = probes.fetch_add(1, Ordering::SeqCst);
                if probe == 0 && !(turn.cancelled)() {
                    // ESP has prepared the generation checkpoint and is
                    // about to enter prefill.
                    let _ = self.in_decoder.lock().unwrap().send(());
                }
                if probe == 1 {
                    // Keep the real decoder at a cooperative stop boundary so
                    // fast hardware stays in flight until the alarm is due.
                    let started = Instant::now();
                    while !(turn.cancelled)() && started.elapsed() < Duration::from_secs(25) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                (turn.cancelled)()
            };
            let result = DecisionDriver::decide(
                &self.model,
                &Turn {
                    cancelled: &stopped,
                    ..*turn
                },
            );
            if let Err(DecisionError::Failed(detail)) = &result {
                println!("real decoder returned: {detail}");
                self.interrupted
                    .store(detail.contains("interrupted at a token boundary"), Ordering::SeqCst);
            }
            result
        }
    }

    let model = tests::pinned_model();
    let (entered, in_decoder) = mpsc::channel();
    let witness = Arc::new(Witness {
        model,
        in_decoder: Mutex::new(entered),
        calls: AtomicUsize::new(0),
        interrupted: AtomicBool::new(false),
    });
    let dir = tempfile::tempdir().unwrap();
    let (send, wake) = mpsc::channel();
    let samples = AtomicUsize::new(0);
    let remaining = Duration::from_secs(15);
    let started = Instant::now();
    let clock = || {
        if samples.fetch_add(1, Ordering::SeqCst) == 0 {
            1
        } else {
            1 + LIMITS.elapsed_ms - remaining.as_millis() as u64
                + started.elapsed().as_millis() as u64
        }
    };
    pollster::block_on(async {
        let mut host = Driver::new(
            muniment::DirectoryBackend::open(dir.path()).unwrap(),
            owner(),
            ID,
            Arc::new(move || {
                let _ = send.send(());
            }),
        )
        .with_decider(Decider::new(witness.clone(), 64));
        host.open(SUBJECT).await.unwrap();
        host.begin(inputs(), &Granted, &clock, &|_| true)
            .await
            .unwrap();
        wake.recv_timeout(WAIT)
            .expect("the initial step wakes the host");
        host.poll(&Granted, &clock, &|_| true)
            .await
            .unwrap()
            .unwrap();
        in_decoder
            .recv_timeout(remaining)
            .expect("the real decoder entered before expiry");
        println!("real decoder entered prefill at {:?}", started.elapsed());
        wake.recv_timeout(remaining)
            .expect("deadline wakes the idle host");
        let cancellation_wake = started.elapsed();
        let exhausted = host
            .poll(&Granted, &clock, &|_| true)
            .await
            .unwrap()
            .expect("the host receives the terminal view");
        assert_eq!(exhausted.phase, RunStatus::BudgetExhausted);
        println!(
            "deadline wake at {cancellation_wake:?}, exhaustion recorded at {:?}",
            started.elapsed()
        );
        while host.busy() {
            if host.poll(&Granted, &clock, &|_| true).await.unwrap().is_none() {
                wake.recv_timeout(Duration::from_secs(300))
                    .expect("real decoder finishes the in-flight device work and wakes the host");
            }
        }
        assert!(witness.interrupted.load(Ordering::SeqCst));
        println!("real decoder joined at {:?}", started.elapsed());
        drop(host);

        let mut reopened = Driver::new(
            muniment::DirectoryBackend::open(dir.path()).unwrap(),
            owner(),
            ID,
            Arc::new(|| {}),
        )
        .with_decider(Decider::new(witness.clone(), 64));
        reopened.open(SUBJECT).await.unwrap();
        let view = reopened.recover(&Granted, &clock).await.unwrap();
        assert_eq!(view.phase, RunStatus::BudgetExhausted);
        assert!(view.proposal.is_none() && view.turns.is_empty());
        assert_eq!((view.usage.decisions, view.usage.tokens), (2, 64));
        assert!(!reopened.busy());
        assert_eq!(witness.calls.load(Ordering::SeqCst), 1);
    });
}

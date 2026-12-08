// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! A host whose custodian is not running (persona document D62): the
//! start is a waiting refusal, and nothing binds. The endpoint here is one
//! nothing listens on, never the installed custodian's.

use std::path::Path;
use std::time::Duration;

use distillery::mesh_host::app::{self, AppError};
use distillery::mesh_host::settings::HostSettings;

/// An endpoint nothing listens on.
fn nowhere(dir: &Path) -> String {
    if cfg!(windows) {
        format!(r"\\.\pipe\distillery-absent-{}", std::process::id())
    } else {
        dir.join("absent.sock").display().to_string()
    }
}

fn settings(dir: &Path, more: &str) -> HostSettings {
    let text = format!(
        "data_root = '{root}'\nbind = \"loopback\"\n[identity]\nprofile = \"mesh\"\n\
         source = \"custodian\"\nendpoint = '{endpoint}'\ntimeout_secs = 1\n{more}\n\
         [discovery]\nmdns = false\n",
        root = dir.join("data").display(),
        endpoint = nowhere(dir),
    );
    let file = dir.join("host.toml");
    std::fs::write(&file, text).unwrap();
    HostSettings::load(&file).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_absent_custodian_is_a_waiting_refusal_and_binds_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let waiting = settings(dir.path(), "retry_secs = 1");

    // One attempt says the custodian may answer later.
    let once = app::start(&waiting).await;
    assert!(
        matches!(&once, Err(AppError::CustodyWaiting(said)) if said.contains("not running")),
        "{:?}",
        once.err().map(|e| e.to_string())
    );

    // By default the host waits: it is still asking after two refusals.
    let mut refusals = 0;
    let asked = app::start_when_custody_answers(&waiting, |_| refusals += 1);
    let gave_up = tokio::time::timeout(Duration::from_secs(6), asked).await;
    assert!(gave_up.is_err(), "a waiting host does not give up");
    assert!(refusals >= 2, "it asked again: {refusals}");

    // `wait_for_custody = false`: the same refusal ends the start.
    let leaving = settings(dir.path(), "wait_for_custody = false");
    let left = app::start_when_custody_answers(&leaving, |_| panic!("not waiting")).await;
    assert!(matches!(left, Err(AppError::CustodyWaiting(_))));

    // `--check` says why there is no carrier key instead of failing.
    assert!(app::describe(&waiting).contains("not running"));
}

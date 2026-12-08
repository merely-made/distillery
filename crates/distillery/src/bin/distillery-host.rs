// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! `distillery-host`: a resident Distillery host started from a TOML file.
//!
//! ```text
//! distillery-host --settings host.toml            run until Ctrl-C
//! distillery-host --settings host.toml --check    print the effective settings
//! ```
//!
//! The file is written by a person; see `distillery-host.example.toml` beside
//! this source for every key. Unknown keys are refused. `--check` reads the
//! file, binds nothing, and prints the identity source and the carrier key
//! other hosts list under `[discovery] peers`, or says custody is locked or
//! unreachable.
//!
//! The identity is `[identity] source = "custodian"`: the host connects to
//! the installed custodian as app `distillery` and takes this device's keys
//! and documents from it (persona document D52). The custodian must speak as
//! `profile`. `source = "seed-file"` reads a master seed from disk and is
//! accepted only in builds with the `seed-identity` feature, for tests and
//! fixtures.
//!
//! A host started while the custodian is locked or not running stays up,
//! off the network, and asks again every `identity.retry_secs` until it
//! answers; `identity.wait_for_custody = false` makes it exit instead.
//!
//! On start the host prints one `listening` line with its carrier key, its
//! author key, the mesh id and a ticket. A peer listing this host needs the carrier key
//! and one of the addresses in the ticket; the port is chosen by the system
//! each run unless `port` is set.

use std::path::PathBuf;
use std::process::ExitCode;

use distillery::ResidentReceipt;
use distillery::mesh_host::Step;
use distillery::mesh_host::app::{self, AppError};
use distillery::mesh_host::settings::{HostSettings, to_hex};
use transport::Transport;

fn usage() -> ExitCode {
    eprintln!("usage: distillery-host --settings <file.toml> [--check]");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut path: Option<PathBuf> = None;
    let mut check = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--settings" => path = args.next().map(PathBuf::from),
            "--check" => check = true,
            _ => return usage(),
        }
    }
    let Some(path) = path else {
        return usage();
    };
    let settings = match HostSettings::load(&path) {
        Ok(settings) => settings,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::from(2);
        },
    };
    if check {
        print!("{}", app::describe(&settings));
        return ExitCode::SUCCESS;
    }
    let runtime = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("runtime: {error}");
            return ExitCode::FAILURE;
        },
    };
    match runtime.block_on(run(settings)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        },
    }
}

async fn run(settings: HostSettings) -> Result<(), AppError> {
    // D62: a host the custodian does not answer waits for it, off the network.
    let mut last = String::new();
    let started = app::start_when_custody_answers(&settings, |error| {
        let said = error.to_string();
        if said != last {
            eprintln!("waiting: {said}");
            last = said;
        }
    });
    let mut resident = tokio::select! {
        started = started => started?,
        _ = tokio::signal::ctrl_c() => return Ok(()),
    };
    let key = to_hex(&resident.transport().carrier().local_peer_id().to_bytes());
    let author = to_hex(&resident.authority().host().me());
    let ticket = resident
        .transport()
        .ticket()
        .await
        .map_err(|e| AppError::Other(format!("ticket: {e}")))?;
    let mesh = to_hex(&resident.authority().host().synced().mesh_id());
    println!("listening key={key} author={author} mesh={mesh} ticket={ticket}");
    let stop = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    let run = resident
        .run_until(stop, |receipt| match receipt {
            ResidentReceipt::Tick { steps } => {
                for step in steps.iter().filter(|s| !matches!(s, Step::Idle | Step::Heartbeat { .. })) {
                    println!("step {step:?}");
                }
            },
            other => println!("resident {other:?}"),
        })
        .await;
    let closed = resident.shutdown().await;
    run.map_err(|e| AppError::Other(e.to_string()))?;
    closed.map_err(|e| AppError::Other(e.to_string()))
}

use std::path::PathBuf;
use std::process::ExitCode;

use distillery::ResidentReceipt;
use distillery::mesh_host::Step;
use distillery::mesh_host::app::{self, AppError};
use distillery::mesh_host::settings::HostSettings;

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
    let mut last = String::new();
    let started = app::start_when_custody_answers(&settings, |error| {
        let said = error.to_string();
        if said != last {
            eprintln!("waiting: {said}");
            last = said;
        }
    });
    let hosting = tokio::select! {
        started = started => started?,
        _ = tokio::signal::ctrl_c() => return Ok(()),
    };
    println!("{}", hosting.listening_line().await?);
    let mut resident = hosting.resident;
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

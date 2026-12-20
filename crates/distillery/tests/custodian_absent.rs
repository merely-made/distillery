use std::path::Path;
use std::time::Duration;

use distillery::mesh_host::app::{self, AppError};
use distillery::mesh_host::settings::HostSettings;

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

    let once = app::start(&waiting).await;
    assert!(
        matches!(&once, Err(AppError::CustodyWaiting(said)) if said.contains("not running")),
        "{:?}",
        once.err().map(|e| e.to_string())
    );

    let mut refusals = 0;
    let asked = app::start_when_custody_answers(&waiting, |_| refusals += 1);
    let gave_up = tokio::time::timeout(Duration::from_secs(6), asked).await;
    assert!(gave_up.is_err(), "a waiting host does not give up");
    assert!(refusals >= 2, "it asked again: {refusals}");

    let leaving = settings(dir.path(), "wait_for_custody = false");
    let left = app::start_when_custody_answers(&leaving, |_| panic!("not waiting")).await;
    assert!(matches!(left, Err(AppError::CustodyWaiting(_))));

    assert!(app::describe(&waiting).contains("not running"));
}

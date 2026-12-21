use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

const SOON: Duration = Duration::from_millis(1);

fn locked<T>() -> Result<T, AppError> {
    Err(AppError::CustodyWaiting("locked".into()))
}

#[tokio::test]
async fn a_waiting_refusal_is_tried_again_and_any_other_ends_it() {
    let tries = AtomicUsize::new(0);
    let mut heard = Vec::new();
    let answered = retrying(
        Some(SOON),
        |error| heard.push(error.to_string()),
        || {
            let attempt = tries.fetch_add(1, Ordering::SeqCst);
            async move {
                match attempt {
                    0 | 1 => locked(),
                    _ => Ok(attempt),
                }
            }
        },
    )
    .await;
    assert_eq!(answered.unwrap(), 2);
    assert_eq!(heard, ["custody: locked", "custody: locked"]);

    let once = retrying(None, |_| panic!("not waiting"), || async { locked::<()>() }).await;
    assert!(matches!(once, Err(AppError::CustodyWaiting(_))));

    let tries = AtomicUsize::new(0);
    let failed = retrying(Some(SOON), |_| panic!("not waiting"), || {
        tries.fetch_add(1, Ordering::SeqCst);
        async { Err::<(), _>(AppError::Identity("another profile".into())) }
    })
    .await;
    assert!(matches!(failed, Err(AppError::Identity(_))));
    assert_eq!(tries.load(Ordering::SeqCst), 1);
}

#[test]
fn only_a_locked_custody_is_a_waiting_refusal() {
    let locked = AppError::from(InstalledError::Custody(CustodyError::Locked));
    assert!(matches!(locked, AppError::CustodyWaiting(_)));
    let refused = AppError::from(InstalledError::Custody(CustodyError::Refused("no".into())));
    assert!(matches!(refused, AppError::Installed(_)));
}

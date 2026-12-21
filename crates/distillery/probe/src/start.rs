use core::sync::atomic::{AtomicBool, Ordering};

static RAN: AtomicBool = AtomicBool::new(false);

pub fn run_static_constructors_once() {
    if RAN.swap(true, Ordering::AcqRel) {
        return;
    }
    unsafe extern "C" {
        fn __wasm_call_ctors();
    }
    unsafe { __wasm_call_ctors() }
}

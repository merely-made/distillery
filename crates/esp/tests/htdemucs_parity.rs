use esp::audio::separation::{Architecture, Device, LoadError, Precision, load};

#[test]
fn the_loader_reaches_the_htdemucs_module() {
    assert!(Architecture::HtDemucs.is_built());
    let result = load(
        Architecture::HtDemucs,
        &[],
        Precision::Full,
        &Device::flex(),
    );
    assert!(matches!(result, Err(LoadError::Invalid(_))));
}

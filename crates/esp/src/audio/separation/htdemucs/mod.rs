use super::{Device, LoadError, ModelFile, Precision, SeparationModel};

pub(super) fn load_boxed(
    files: &[ModelFile<'_>],
    precision: Precision,
    device: &Device,
) -> Result<Box<dyn SeparationModel>, LoadError> {
    let _ = (files, precision, device);
    Err(LoadError::Invalid("HTDemucs is not ported yet".into()))
}

use esp::infer::{GenerationRequest, Image};

use super::{InferenceLane, InferenceLaneError, RunRecord};

pub(super) fn needs_images(record: &RunRecord) -> bool {
    record.request.images.iter().any(|image| !image.has_pixels())
}

pub(super) fn supplied_request(
    record: &RunRecord,
    images: &[Image],
) -> Result<Option<GenerationRequest>, InferenceLaneError> {
    if images.is_empty() && !needs_images(record) {
        return Ok(None);
    }
    let mut request = record.request.clone();
    request
        .supply_images(images)
        .map_err(|error| InferenceLaneError::Images(error.to_string()))?;
    Ok(Some(request))
}

impl InferenceLane {
    pub fn resume_with_images(
        &self,
        run: &str,
        reason: &str,
        images: &[Image],
    ) -> Result<(), InferenceLaneError> {
        self.resume_run(run, reason, images)
    }
}

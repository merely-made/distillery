use eidetic::{Hash, ManifestId};
use std::io::BufReader;
use std::path::Path;

const CHUNK: usize = 16 << 20;

pub fn streamed_blob_id(path: &Path) -> std::io::Result<ManifestId> {
    let file = std::fs::File::open(path)?;
    Hash::from_reader(BufReader::with_capacity(CHUNK, file)).map(ManifestId::from_hash)
}

#[cfg(feature = "inference-inkling")]
pub fn inkling_gpu_decider(
    directory: &Path,
    settings: &esp::infer::inkling::InklingSettings,
    acceptance: esp::infer::Acceptance,
    model_id: &str,
    render: super::ChatPrompt,
) -> Result<super::ModelDecider, super::DecideError> {
    use super::DecideError;
    use esp::infer::inkling::{Checkpoint, open_provider};
    let failed = |what: &str, error: std::io::Error| DecideError::Failed(format!("{what}: {error}"));
    let (device, facts) =
        crate::inference::best_gpu_inference_device().map_err(DecideError::Unsupported)?;
    let placement = format!("burn-wgpu on {facts}");
    let config = std::fs::read(directory.join("config.json")).map_err(|e| failed("config.json", e))?;
    let tokenizer =
        std::fs::read(directory.join("tokenizer.json")).map_err(|e| failed("tokenizer.json", e))?;
    let weights = streamed_blob_id(&Checkpoint::weights_path(directory)?)
        .map_err(|e| failed("weights file", e))?;
    let provider = open_provider(directory, settings, &device, model_id, &placement)?.with_acceptance(acceptance);
    let manifest = serde_json::to_vec(&[ManifestId::of_blob(&config), weights])
        .map_err(|error| DecideError::Failed(error.to_string()))?;
    super::ModelDecider::bind(
        provider,
        ManifestId::of_blob(&manifest),
        ManifestId::of_blob(&tokenizer),
        render,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_a_file_gives_the_id_of_its_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("blob");
        let bytes: Vec<u8> = (0..CHUNK + 12_345).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(streamed_blob_id(&path).unwrap(), ManifestId::of_blob(&bytes));
        assert!(streamed_blob_id(&directory.path().join("absent")).is_err());
    }
}

use super::StereoBuffer;
use crate::audio::Cancelled;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SeparateError {
    #[error("sample rate mismatch: the model runs at {expected} Hz, the buffer says {got} Hz")]
    SampleRate { expected: u32, got: u32 },
    #[error("separation cancelled")]
    Cancelled,
}

impl From<Cancelled> for SeparateError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

pub trait SeparationModel: Send {
    fn sample_rate(&self) -> u32;

    fn stem_names(&self) -> &[String];

    fn separate_at_model_rate(
        &self,
        input: &StereoBuffer,
        progress: &dyn Fn(f32),
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<StereoBuffer>, Cancelled>;

    fn separate(
        &self,
        input: &StereoBuffer,
        progress: &dyn Fn(f32),
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<StereoBuffer>, SeparateError> {
        let expected = self.sample_rate();
        if input.sample_rate != expected {
            return Err(SeparateError::SampleRate {
                expected,
                got: input.sample_rate,
            });
        }
        if input.frames() == 0 {
            progress(1.0);
            let empty = StereoBuffer::new(expected, Vec::new());
            return Ok(vec![empty; self.stem_names().len()]);
        }
        Ok(self.separate_at_model_rate(input, progress, cancel)?)
    }
}

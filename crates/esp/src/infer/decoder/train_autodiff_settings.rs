use serde::{Deserialize, Serialize};

use super::lora::supported_target_module;
use crate::infer::provider::InferError;

pub const TRAINED_PEFT_VERSION_AUTODIFF: &str = "esp-trainer-v1";
pub const TRAINED_ADAPTER_FORMAT_VERSION_AUTODIFF: &str = "peft-esp-trainer-v1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AutodiffLoraSettings {
    pub rank: u16,
    pub alpha: f32,
    pub target_modules: Vec<String>,
    pub steps: u32,
    pub learning_rate: f64,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
}

impl AutodiffLoraSettings {
    pub fn validate(&self) -> Result<(), InferError> {
        if self.rank == 0 {
            return Err(InferError::InvalidConfig("trainer rank must be > 0".into()));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(InferError::InvalidConfig(
                "trainer alpha must be finite and > 0".into(),
            ));
        }
        if self.steps == 0 {
            return Err(InferError::InvalidConfig(
                "trainer steps must be > 0".into(),
            ));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(InferError::InvalidConfig(
                "trainer learning_rate must be finite and > 0".into(),
            ));
        }
        for (label, value) in [("beta1", self.beta1), ("beta2", self.beta2)] {
            if !value.is_finite() || !(0.0..1.0).contains(&value) {
                return Err(InferError::InvalidConfig(format!(
                    "trainer {label} must be finite and in [0, 1)"
                )));
            }
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(InferError::InvalidConfig(
                "trainer epsilon must be finite and > 0".into(),
            ));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(InferError::InvalidConfig(
                "trainer weight_decay must be finite and >= 0".into(),
            ));
        }
        if self.target_modules.is_empty() {
            return Err(InferError::InvalidConfig(
                "trainer target_modules must name at least one projection".into(),
            ));
        }
        for (index, module) in self.target_modules.iter().enumerate() {
            if !supported_target_module(module) {
                return Err(InferError::InvalidConfig(format!(
                    "trainer target_modules entry {module:?} is not a supported llama \
                     attention projection; expected q_proj, k_proj, v_proj, or o_proj"
                )));
            }
            if self.target_modules[..index].contains(module) {
                return Err(InferError::InvalidConfig(format!(
                    "trainer target_modules repeats {module:?}"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn scale(&self) -> f32 {
        self.alpha / f32::from(self.rank)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> AutodiffLoraSettings {
        AutodiffLoraSettings {
            rank: 1,
            alpha: 8.0,
            target_modules: vec!["v_proj".into()],
            steps: 8,
            learning_rate: 0.05,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1.0e-8,
            weight_decay: 0.0,
        }
    }

    #[test]
    fn settings_reject_ambiguous_hyperparameters() {
        for (mutate, needle) in [
            (
                Box::new(|s: &mut AutodiffLoraSettings| s.rank = 0) as Box<dyn Fn(&mut _)>,
                "rank",
            ),
            (
                Box::new(|s: &mut AutodiffLoraSettings| s.alpha = f32::INFINITY),
                "alpha",
            ),
            (
                Box::new(|s: &mut AutodiffLoraSettings| s.steps = 0),
                "steps",
            ),
            (
                Box::new(|s: &mut AutodiffLoraSettings| s.learning_rate = 0.0),
                "learning_rate",
            ),
            (
                Box::new(|s: &mut AutodiffLoraSettings| s.beta1 = 1.0),
                "beta1",
            ),
            (
                Box::new(|s: &mut AutodiffLoraSettings| s.beta2 = -0.1),
                "beta2",
            ),
            (
                Box::new(|s: &mut AutodiffLoraSettings| s.epsilon = 0.0),
                "epsilon",
            ),
            (
                Box::new(|s: &mut AutodiffLoraSettings| s.weight_decay = -1.0),
                "weight_decay",
            ),
            (
                Box::new(|s: &mut AutodiffLoraSettings| s.target_modules.clear()),
                "target_modules",
            ),
            (
                Box::new(|s: &mut AutodiffLoraSettings| s.target_modules = vec!["mlp".into()]),
                "not a supported llama",
            ),
            (
                Box::new(|s: &mut AutodiffLoraSettings| {
                    s.target_modules = vec!["q_proj".into(), "q_proj".into()]
                }),
                "repeats",
            ),
        ] {
            let mut broken = settings();
            mutate(&mut broken);
            let error = broken.validate().unwrap_err().to_string();
            assert!(error.contains(needle), "{error} should mention {needle}");
        }
        settings()
            .validate()
            .expect("the baseline settings are valid");
    }

    #[test]
    fn the_manifest_version_is_the_peft_version_with_the_loader_prefix() {
        assert_eq!(
            TRAINED_ADAPTER_FORMAT_VERSION_AUTODIFF,
            format!("peft-{TRAINED_PEFT_VERSION_AUTODIFF}")
        );
    }
}

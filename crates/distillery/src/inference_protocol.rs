use serde::{Deserialize, Serialize};
use std::time::Duration;
#[cfg(feature = "inference-wire")]
pub mod recall;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionIdentity {
    pub session_id: String,
    pub prompt_template_hash: String,
}

pub const INFERENCE_ASK_ROUTE: &str = "inference.ask";

pub const INFERENCE_ASK_NOTICE_POLL: Duration = Duration::from_millis(100);

pub const INFERENCE_RUNS_SCHEMA: &str = "distillery.inference-runs/v1";

pub const ASK_INTENT: &str = "distillery.inference/ask-v1";

pub const CANCEL_INTENT: &str = "distillery.inference/cancel-v1";
pub const PAUSE_INTENT: &str = "distillery.inference/pause-v1";
pub const RESUME_INTENT: &str = "distillery.inference/resume-v1";
pub const ASK_SAMPLED_INTENT: &str = "distillery.inference/ask-sampled-v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SampledAskRequestV1 {
    pub ask: AskRequestV1,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: Option<f32>,
    pub seed: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AskRequestV1 {
    pub run: String,
    pub question: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CancelRequestV1 {
    pub run: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStateV1 {
    Queued,
    Running,
    Paused,
    Finished,
    Cancelled,
    Failed,
}

impl RunStateV1 {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Finished | Self::Cancelled | Self::Failed)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunV1<Session = SessionIdentity> {
    pub run: String,
    pub question: String,
    pub state: RunStateV1,
    pub text: String,
    pub error: Option<String>,
    pub session: Option<Session>,
    #[serde(default)]
    pub tokens: usize,
    #[serde(default)]
    pub continuations: Vec<Continuation>,
    #[cfg(feature = "inference-wire")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recall: Option<recall::RecallEvidence>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceRunsV1<Session = SessionIdentity> {
    pub schema: String,
    pub model: Option<String>,
    pub session: Option<Session>,
    pub load_error: Option<String>,
    pub runs: Vec<RunV1<Session>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Continuation {
    pub device: String,
    pub at_token: usize,
    pub reason: String,
    pub first_differing_token: Option<usize>,
    #[serde(default)]
    pub compared_token_ids_hash: Option<String>,
}

pub const DEFAULT_STAGE_CALL_TIMEOUT_MS: u64 = 300_000;

fn default_stage_call_timeout_ms() -> u64 {
    DEFAULT_STAGE_CALL_TIMEOUT_MS
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AutomaticStageSettings {
    pub local_resident_bytes: u64,
    pub worker_layer_bytes: u64,
    pub max_peers: usize,
    pub max_hidden_bytes: usize,
    pub discovery_timeout_ms: u64,
    pub discovery_every_ms: u64,
    pub lease_wait_ms: u64,
    #[serde(default = "default_stage_call_timeout_ms")]
    pub call_timeout_ms: u64,
    pub poll_every_ms: u64,
    pub lease_duration_ms: u64,
    pub heartbeat_ms: u64,
}

impl AutomaticStageSettings {
    pub fn validate(&self) -> Result<(), String> {
        if !(2..=64).contains(&self.max_peers)
            || self.discovery_timeout_ms == 0
            || self.discovery_every_ms == 0
            || self.lease_wait_ms == 0
            || self.poll_every_ms == 0
            || self.call_timeout_ms < self.lease_wait_ms
            || self.call_timeout_ms > mesh::lease::MAX_LEASE_DURATION_MS
            || [
                self.discovery_timeout_ms,
                self.discovery_every_ms,
                self.lease_wait_ms,
                self.poll_every_ms,
            ]
            .iter()
            .any(|ms| *ms > mesh::lease::MAX_LEASE_DURATION_MS)
            || !(20..=256 * 1024 * 1024).contains(&self.max_hidden_bytes)
        {
            return Err("automatic stage bounds or cadences are invalid".into());
        }
        self.terms().validate().map_err(|e| e.to_string())
    }
    pub fn terms(&self) -> mesh::LeaseTerms {
        mesh::LeaseTerms::new(self.lease_duration_ms, self.heartbeat_ms)
    }
}

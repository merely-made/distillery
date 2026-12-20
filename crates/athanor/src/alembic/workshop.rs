use serde::{Deserialize, Serialize};

pub type Digest = [u8; 32];

pub const PUBLIC_EXAMPLE: [(&str, &str, &str, &str); 3] = [
    ("A", "1", "Field notes", "A retained copy remains readable when its origin is offline."),
    ("B", "2", "Field notes", "The café note cites version 2 of its source."),
    ("C", "1", "Local research note", "Acceptance finishes after the destination confirms storage."),
];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Owner {
    pub host: String,
    pub workspace: String,
    pub session: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub owner: Owner,
    pub resource: String,
    pub version: String,
    pub content_digest: Digest,
    pub start: u64,
    pub end: u64,
    pub title: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Passage {
    pub source: Source,
    pub text: String,
    pub text_digest: Digest,
    pub public: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Correlation {
    pub run: u64,
    pub step: u64,
    pub attempt: u64,
    pub generation: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    pub schema: u32,
    pub definition: Digest,
    pub installation: [u8; 16],
    pub run: u64,
    pub sources: Vec<Passage>,
    pub djot: String,
    pub digest: Digest,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Destination {
    pub owner: Owner,
    pub graph: String,
    pub revision: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Acceptance {
    pub operation: Digest,
    pub proposal: Digest,
    pub destination: Destination,
    pub human: [u8; 32],
    pub installation: [u8; 16],
    pub run: u64,
    pub proposing_subject: [u8; 32],
    pub requested_at_ms: u64,
    pub deadline_at_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Receipt {
    pub operation: Digest,
    pub proposal: Digest,
    pub destination: Destination,
    pub resource: String,
    pub storage_witness: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Review {
    Generating,
    AwaitingReview,
    Rejected,
    Applying(Acceptance),
    Reconciling(Acceptance),
    Added {
        acceptance: Acceptance,
        receipt: Receipt,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Usage {
    pub decisions: u64,
    pub tool_calls: u64,
    pub tokens: u64,
    pub elapsed_ms: u64,
    pub consecutive_failures: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub decisions: u64,
    pub tool_calls: u64,
    pub tokens: u64,
    pub elapsed_ms: u64,
    pub consecutive_failures: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InstallationStatus {
    Active,
    Paused,
    Revoked,
    Dissolved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RunStatus {
    Installed,
    Ready(Correlation),
    Awaiting(Correlation),
    Paused(Correlation),
    Reconciling(Correlation),
    Completed,
    Refused,
    Cancelled,
    Failed,
    BudgetExhausted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Control {
    Run,
    Pause,
    Resume,
    Revoke,
    Dissolve,
    Accept,
    Reject,
    Reconcile,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelTurn {
    pub correlation: Correlation,
    pub reserved: u64,
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<crate::decision::DecisionSession>,
    pub tokens: u64,
    pub failure: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkshopView {
    pub installation: [u8; 16],
    pub run: Option<u64>,
    pub generation: u64,
    pub lifecycle: InstallationStatus,
    pub phase: RunStatus,
    pub review: Option<Review>,
    pub proposal: Option<Proposal>,
    pub usage: Usage,
    pub limits: Option<Limits>,
    pub turns: Vec<ModelTurn>,
    pub controls: Vec<Control>,
}

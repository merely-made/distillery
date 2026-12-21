use serde_json::Value;
use std::collections::VecDeque;
use std::sync::Mutex;

#[derive(Clone, Copy)]
pub struct Turn<'a> {
    pub context: &'a str,
    pub operations: &'a Value,
    pub max_tokens: usize,
    pub cancelled: &'a dyn Fn() -> bool,
}

impl std::fmt::Debug for Turn<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Turn")
            .field("context", &self.context)
            .field("operations", &self.operations)
            .field("max_tokens", &self.max_tokens)
            .field("cancelled", &(self.cancelled)())
            .finish()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "workshop", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "workshop", serde(deny_unknown_fields))]
pub struct DecisionSession {
    pub session_id: String,
    pub prompt_template_hash: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    pub value: Value,
    pub provider: String,
    pub session: Option<DecisionSession>,
    pub tokens: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecisionError {
    Unsupported(String),
    Invalid(String),
    Failed(String),
}

impl std::fmt::Display for DecisionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "decision: {self:?}")
    }
}
impl std::error::Error for DecisionError {}

pub trait DecisionDriver: Send + Sync {
    fn decide(&self, turn: &Turn<'_>) -> Result<Decision, DecisionError>;
}

#[derive(Debug, Default)]
pub struct Scripted(Mutex<VecDeque<Value>>);

impl Scripted {
    pub fn new(decisions: impl IntoIterator<Item = Value>) -> Self {
        Self(Mutex::new(decisions.into_iter().collect()))
    }
}

impl DecisionDriver for Scripted {
    fn decide(&self, _: &Turn<'_>) -> Result<Decision, DecisionError> {
        let next = self
            .0
            .lock()
            .map_err(|_| DecisionError::Failed("script lock poisoned".into()))?
            .pop_front();
        next.map(|value| Decision {
            value,
            provider: "athanor.scripted".into(),
            session: None,
            tokens: 0,
        })
        .ok_or_else(|| DecisionError::Failed("script exhausted".into()))
    }
}

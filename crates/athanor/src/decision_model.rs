use crate::decision::{Decision, DecisionDriver, DecisionError, DecisionSession, Turn};
use distillery::decision::{DecideError, ModelDecider};

impl DecisionDriver for ModelDecider {
    fn decide(&self, turn: &Turn<'_>) -> Result<Decision, DecisionError> {
        match self.decide_until(
            turn.context,
            turn.operations,
            turn.max_tokens,
            turn.cancelled,
        ) {
            Ok(decision) => {
                let session = decision.checkpoint.session.as_ref().ok_or_else(|| {
                    DecisionError::Failed("model decision lacks its session".into())
                })?;
                Ok(Decision {
                    value: decision.value,
                    provider: decision.provider,
                    session: Some(DecisionSession {
                        session_id: session.session_id.clone(),
                        prompt_template_hash: session.prompt_template_hash.clone(),
                    }),
                    tokens: decision.tokens,
                })
            },
            Err(DecideError::Unsupported(detail)) => Err(DecisionError::Unsupported(detail)),
            Err(DecideError::Invalid(detail)) => Err(DecisionError::Invalid(detail)),
            Err(DecideError::Failed(detail)) => Err(DecisionError::Failed(detail)),
        }
    }
}

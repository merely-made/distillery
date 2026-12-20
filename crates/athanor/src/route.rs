use std::collections::BTreeMap;
use std::fmt::Write as _;

use chirograph::{
    ActionFormError, AdvertisedAction, Carrier, CarrierError, CarrierRequestBody,
    CarrierResponseBody, IntentInvocation, IntentResult, ProjectionSnapshot, Revision, SceneEpoch,
};
use sceno::InstanceId;
use serde_json::{Value, json};

use crate::decision::{Decision, DecisionDriver, DecisionError, Turn};

pub const DECLINE: &str = "decline";

#[derive(Clone, Debug, PartialEq)]
pub struct Offered {
    pub instance: InstanceId,
    pub action: AdvertisedAction,
}

#[derive(Clone, Copy)]
pub struct RouteTurn<'a> {
    pub context: &'a str,
    pub may_decline: bool,
    pub max_tokens: usize,
    pub cancelled: &'a dyn Fn() -> bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Declined,
    Accepted,
    Refused(String),
    Stale {
        epoch: SceneEpoch,
        revision: Revision,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Turned {
    pub decision: Decision,
    pub outcome: Outcome,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RouteError {
    NothingOffered,
    Decision(DecisionError),
    NotOffered(String),
    Payload(ActionFormError),
    Carrier(CarrierError),
    Unexpected(String),
}

impl std::fmt::Display for RouteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "route turn: {self:?}")
    }
}
impl std::error::Error for RouteError {}

pub fn offered(snapshot: &ProjectionSnapshot) -> Vec<Offered> {
    let mut seen: BTreeMap<(u32, String), usize> = BTreeMap::new();
    let mut found = Vec::new();
    for (index, slot) in snapshot.scene.tables.items.iter().enumerate() {
        if slot.is_none() {
            continue;
        }
        let instance = InstanceId(u32::try_from(index).unwrap_or(u32::MAX));
        let offers = snapshot.presentation.offers_for(instance).unwrap_or(&[]);
        for action in offers.iter().flat_map(|offer| &offer.semantics.actions) {
            *seen
                .entry((instance.0, action.intent.0.clone()))
                .or_default() += 1;
            let usable = action.input_form.as_ref().is_some_and(|form| {
                form.schema == action.payload_schema && form.validate().is_ok()
            });
            if usable {
                found.push(Offered {
                    instance,
                    action: action.clone(),
                });
            }
        }
    }
    found.retain(|offer| seen[&(offer.instance.0, offer.action.intent.0.clone())] == 1);
    found
}

pub fn operations(offers: &[Offered], may_decline: bool) -> Result<Value, RouteError> {
    let mut alternatives = Vec::new();
    for offer in offers {
        let form = offer.action.input_form.as_ref().ok_or_else(|| {
            RouteError::NotOffered(format!("{} has no input form", offer.action.intent.0))
        })?;
        let mut properties = serde_json::Map::new();
        properties.insert("instance".into(), json!({"const": offer.instance.0}));
        properties.insert("intent".into(), json!({"const": offer.action.intent.0}));
        if !form.fields.is_empty() {
            properties.insert(
                "values".into(),
                form.values_schema().map_err(RouteError::Payload)?,
            );
        }
        alternatives.push(closed(properties));
    }
    if may_decline {
        let mut properties = serde_json::Map::new();
        properties.insert(DECLINE.into(), json!({"const": true}));
        alternatives.push(closed(properties));
    }
    match alternatives.len() {
        0 => Err(RouteError::NothingOffered),
        1 => Ok(alternatives.remove(0)),
        _ => Ok(json!({"anyOf": alternatives})),
    }
}

fn closed(properties: serde_json::Map<String, Value>) -> Value {
    let required: Vec<&String> = properties.keys().collect();
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    })
}

pub fn describe(offers: &[Offered], may_decline: bool) -> String {
    let mut text = String::from("Actions you may choose:\n");
    for offer in offers {
        let action = &offer.action;
        let _ = writeln!(
            text,
            "- instance {}, intent \"{}\": {}. {} (effect: {:?})",
            offer.instance.0, action.intent.0, action.label, action.explanation, action.effect
        );
        for field in action.input_form.iter().flat_map(|form| &form.fields) {
            let choices: Vec<String> = field
                .choices
                .iter()
                .map(|choice| format!("\"{}\" = {}", choice.value, choice.label))
                .collect();
            let optional = if field.required { "" } else { ", optional" };
            let _ = writeln!(
                text,
                "  value \"{}\" ({}{optional}): {}",
                field.name,
                field.label,
                choices.join("; ")
            );
        }
    }
    if may_decline {
        let _ = writeln!(text, "- or decline with {{\"{DECLINE}\": true}}");
    }
    text
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    Decline,
    Invoke(IntentInvocation),
}

pub fn choose(
    snapshot: &ProjectionSnapshot,
    offers: &[Offered],
    may_decline: bool,
    decision: &Value,
) -> Result<Choice, RouteError> {
    if decision.get(DECLINE).is_some() {
        return if may_decline && *decision == json!({DECLINE: true}) {
            Ok(Choice::Decline)
        } else {
            Err(RouteError::NotOffered(decision.to_string()))
        };
    }
    let instance = decision.get("instance").and_then(Value::as_u64);
    let intent = decision.get("intent").and_then(Value::as_str);
    let offer = offers
        .iter()
        .find(|offer| {
            Some(u64::from(offer.instance.0)) == instance
                && Some(offer.action.intent.0.as_str()) == intent
        })
        .ok_or_else(|| RouteError::NotOffered(decision.to_string()))?;
    let form = offer
        .action
        .input_form
        .as_ref()
        .ok_or_else(|| RouteError::NotOffered(decision.to_string()))?;
    let values = decision.get("values").cloned().unwrap_or_else(|| json!({}));
    let payload = form
        .compose_payload_json(&offer.action.payload_schema, &values)
        .map_err(RouteError::Payload)?;
    Ok(Choice::Invoke(IntentInvocation {
        session: snapshot.session.clone(),
        target: offer.instance,
        observed_epoch: snapshot.scene.epoch,
        observed_revision: snapshot.scene.revision,
        intent: offer.action.intent.0.clone(),
        payload,
    }))
}

pub fn turn<C: Carrier + ?Sized>(
    driver: &dyn DecisionDriver,
    carrier: &mut C,
    snapshot: &ProjectionSnapshot,
    request: &RouteTurn<'_>,
) -> Result<Turned, RouteError> {
    let offers = offered(snapshot);
    let schema = operations(&offers, request.may_decline)?;
    let context = format!(
        "{}\n\n{}",
        request.context,
        describe(&offers, request.may_decline)
    );
    let decision = driver
        .decide(&Turn {
            context: &context,
            operations: &schema,
            max_tokens: request.max_tokens,
            cancelled: request.cancelled,
        })
        .map_err(RouteError::Decision)?;
    let invocation = match choose(snapshot, &offers, request.may_decline, &decision.value)? {
        Choice::Decline => {
            return Ok(Turned {
                decision,
                outcome: Outcome::Declined,
            });
        },
        Choice::Invoke(invocation) => invocation,
    };
    let outcome = match carrier.request(CarrierRequestBody::Intent(invocation)) {
        Ok(CarrierResponseBody::Intent(IntentResult::Accepted)) => Outcome::Accepted,
        Ok(CarrierResponseBody::Intent(IntentResult::Rejected { reason }))
        | Err(CarrierError::Refused(reason)) => Outcome::Refused(reason),
        Ok(CarrierResponseBody::Intent(IntentResult::Stale {
            current_epoch,
            current_revision,
            ..
        })) => Outcome::Stale {
            epoch: current_epoch,
            revision: current_revision,
        },
        Ok(other) => return Err(RouteError::Unexpected(format!("{other:?}"))),
        Err(error) => return Err(RouteError::Carrier(error)),
    };
    Ok(Turned { decision, outcome })
}

#[cfg(test)]
mod tests;

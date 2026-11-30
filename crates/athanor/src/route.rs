// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! One decision turn over a Graphshell route (station-agent P1, D9 to D11).
//!
//! The operations are the route's advertised actions that carry an input
//! form, each held to the endpoint's exact choices. The decision becomes one
//! intent invocation at the revision the caller read, and the route's owner
//! admits or refuses it. This module holds no authority and keeps no record;
//! the caller journals the decision and its outcome.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use chirograph::{
    ActionFormError, AdvertisedAction, Carrier, CarrierError, CarrierRequestBody,
    CarrierResponseBody, IntentInvocation, IntentResult, ProjectionSnapshot, Revision, SceneEpoch,
};
use sceno::InstanceId;
use serde_json::{Value, json};

use crate::decision::{Decision, DecisionDriver, DecisionError, Turn};

/// The property a declining decision sets.
pub const DECLINE: &str = "decline";

/// One advertised action a turn may offer, on the instance that advertised it.
#[derive(Clone, Debug, PartialEq)]
pub struct Offered {
    pub instance: InstanceId,
    pub action: AdvertisedAction,
}

/// What a route turn asks.
#[derive(Clone, Copy)]
pub struct RouteTurn<'a> {
    /// Context the caller was authorized to read; the offered actions are
    /// described after it.
    pub context: &'a str,
    /// Whether the driver may decide to do nothing (D10).
    pub may_decline: bool,
    pub max_tokens: usize,
    pub cancelled: &'a dyn Fn() -> bool,
}

/// What the route did with the decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Declined,
    Accepted,
    /// The endpoint answered and refused: an ungranted action, a payload it
    /// would not take. The session is intact.
    Refused(String),
    /// The caller read an older revision; nothing was applied.
    Stale {
        epoch: SceneEpoch,
        revision: Revision,
    },
}

/// One turn: the driver's decision and what the route made of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Turned {
    pub decision: Decision,
    pub outcome: Outcome,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RouteError {
    /// No action carries a form and the turn may not decline.
    NothingOffered,
    Decision(DecisionError),
    /// The decision names nothing this turn offered. Nothing was sent.
    NotOffered(String),
    /// The decision's values are not among the endpoint's choices. Nothing
    /// was sent.
    Payload(ActionFormError),
    /// The session ended or its authority lapsed.
    Carrier(CarrierError),
    /// The carrier answered an intent with something else.
    Unexpected(String),
}

impl std::fmt::Display for RouteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "route turn: {self:?}")
    }
}
impl std::error::Error for RouteError {}

/// The actions a turn may offer: each instance's advertised actions whose
/// form is valid and names the action's schema (D9). An intent advertised
/// more than once on one instance is left out, since a decision naming it
/// could not say which form it answered.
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

/// The operations as one JSON Schema: one closed object per offered action,
/// and one for declining when the turn allows it.
///
/// # Errors
/// [`RouteError::NothingOffered`] when there is nothing to choose.
pub fn operations(offers: &[Offered], may_decline: bool) -> Result<Value, RouteError> {
    let mut alternatives = Vec::new();
    for offer in offers {
        let form = offer.action.input_form.as_ref().ok_or_else(|| {
            RouteError::NotOffered(format!("{} has no input form", offer.action.intent.0))
        })?;
        let mut properties = serde_json::Map::new();
        properties.insert("instance".into(), json!({"const": offer.instance.0}));
        properties.insert("intent".into(), json!({"const": offer.action.intent.0}));
        // A form with no fields takes no values; an empty object is left out.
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

/// The offered actions as words for the driver: what each does and what each
/// choice means. The schema holds the values; this says what they are.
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

/// What a decision asks of the route.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    Decline,
    Invoke(IntentInvocation),
}

/// Read a decision against the actions this turn offered, and compose its
/// invocation at the revision the snapshot was read at.
///
/// # Errors
/// When the decision names nothing offered or a value the endpoint did not
/// offer. Nothing is sent.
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

/// One turn: offer the snapshot's actions, take one decision, and invoke it
/// on the route through `carrier`.
///
/// # Errors
/// When nothing can be offered, the driver produces no decision, the
/// decision is not among the offered actions, or the session is gone. A
/// refusal or a stale reply from the route is an [`Outcome`], not an error.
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

// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

use super::*;
use crate::decision::Scripted;
use chirograph::{
    ActionFormChoiceV1, ActionFormFieldV1, ActionFormV1, BoundsRelationship, CachePolicy,
    CarrierNotice, ContentHash, IntentEffect, IntentReference, PresentationBinding,
    PresentationCapability, PresentationCodec, PresentationKey, PresentationManifest,
    PresentationOffer, PresentationSemantics, ProjectionSession, ProtocolVersion, SceneSnapshot,
    SemanticRole,
};
use sceno::{
    Footprint, ProjectedItem, Representation, Scene, Size2, SourceIx, SourceRef, Transform2,
};

const CADENCE: &str = "station.cadence.set";
const CADENCE_SCHEMA: &str = "station.cadence/v1";

fn action(intent: &str, schema: &str, form: Option<ActionFormV1>) -> AdvertisedAction {
    AdvertisedAction {
        intent: IntentReference(intent.into()),
        label: format!("{intent} label"),
        explanation: format!("What {intent} does."),
        payload_schema: schema.into(),
        input_form: form,
        effect: IntentEffect::ExternalEffect,
        icon: None,
    }
}

fn cadence_form() -> ActionFormV1 {
    ActionFormV1::new(CADENCE_SCHEMA).with_field(ActionFormFieldV1::choice(
        "every",
        "Report every",
        [
            ActionFormChoiceV1::new("60s", "Every minute"),
            ActionFormChoiceV1::new("300s", "Every five minutes"),
        ],
    ))
}

/// Board 0 offers a cadence change (with a form) and a refresh (without one).
/// Board 1 advertises a form naming another schema, and one intent twice.
fn snapshot() -> ProjectionSnapshot {
    let boards = [
        vec![
            action(CADENCE, CADENCE_SCHEMA, Some(cadence_form())),
            action("station.refresh", "station.refresh/v1", None),
        ],
        vec![
            action(CADENCE, "station.other/v1", Some(cadence_form())),
            action("station.reset", CADENCE_SCHEMA, Some(cadence_form())),
            action("station.reset", CADENCE_SCHEMA, Some(cadence_form())),
        ],
    ];
    let mut scene = Scene::new();
    let mut manifest = PresentationManifest::default();
    for (index, actions) in boards.into_iter().enumerate() {
        scene
            .sources
            .push(SourceRef::new("station", format!("board-{index}")));
        scene.items.push(ProjectedItem {
            source: SourceIx(index as u32),
            space: Scene::WORLD,
            transform: Transform2::translation(0.0, 0.0),
            footprint: Footprint::Rect {
                size: Size2::new(64.0, 40.0),
            },
            representation: Representation::Card,
            layer: 0,
            visible: true,
            hit: None,
            channels: Vec::new(),
        });
        let key = PresentationKey(format!("board:{index}"));
        manifest.bindings.push(PresentationBinding {
            instance: InstanceId(index as u32),
            key: key.clone(),
        });
        manifest.offers.insert(
            key,
            vec![PresentationOffer {
                codec: PresentationCodec::PortableCardV1,
                resource: ContentHash::of(b"board"),
                byte_size: 5,
                requires: PresentationCapability::PortableCard,
                semantics: PresentationSemantics {
                    label: "Board".into(),
                    role: SemanticRole::Article,
                    bounds: BoundsRelationship::FitWithinFootprint,
                    actions,
                },
            }],
        );
    }
    ProjectionSnapshot {
        version: ProtocolVersion::V1,
        session: ProjectionSession("fixture:station".into()),
        scene: SceneSnapshot::from_dense(SceneEpoch(4), Revision(9), scene).unwrap(),
        presentation: manifest,
        cache_policy: CachePolicy::default(),
    }
}

/// A carrier that answers every intent with one scripted reply and keeps
/// what it was sent.
struct Route {
    reply: Result<CarrierResponseBody, CarrierError>,
    sent: Vec<IntentInvocation>,
}

impl Route {
    fn answering(reply: Result<CarrierResponseBody, CarrierError>) -> Self {
        Self {
            reply,
            sent: Vec::new(),
        }
    }
}

impl Carrier for Route {
    fn request(&mut self, body: CarrierRequestBody) -> Result<CarrierResponseBody, CarrierError> {
        let CarrierRequestBody::Intent(invocation) = body else {
            panic!("the turn sends only intents");
        };
        self.sent.push(invocation);
        self.reply.clone()
    }
    fn take_notice(&mut self) -> Option<CarrierNotice> {
        None
    }
    fn wait_for_notice(&mut self) -> Result<CarrierNotice, CarrierError> {
        Err(CarrierError::Disconnected("fixture".into()))
    }
    fn shutdown(&mut self) -> Result<(), CarrierError> {
        Ok(())
    }
}

fn accepted() -> Result<CarrierResponseBody, CarrierError> {
    Ok(CarrierResponseBody::Intent(IntentResult::Accepted))
}

fn run(decision: Value, may_decline: bool, route: &mut Route) -> Result<Turned, RouteError> {
    turn(
        &Scripted::new([decision]),
        route,
        &snapshot(),
        &RouteTurn {
            context: "Board 0 reports every minute.",
            may_decline,
            max_tokens: 64,
            cancelled: &|| false,
        },
    )
}

fn cadence(every: &str) -> Value {
    json!({"instance": 0, "intent": CADENCE, "values": {"every": every}})
}

#[test]
fn only_a_valid_form_naming_its_own_schema_on_an_unrepeated_intent_is_offered() {
    let offers = offered(&snapshot());
    assert_eq!(offers.len(), 1);
    assert_eq!(offers[0].instance, InstanceId(0));
    assert_eq!(offers[0].action.intent.0, CADENCE);
}

#[test]
fn the_operations_are_closed_and_offer_declining_only_when_asked() {
    let offers = offered(&snapshot());
    let only = operations(&offers, false).unwrap();
    assert_eq!(
        only,
        json!({
            "type": "object",
            "properties": {
                "instance": {"const": 0},
                "intent": {"const": CADENCE},
                "values": cadence_form().values_schema().unwrap(),
            },
            "required": ["instance", "intent", "values"],
            "additionalProperties": false,
        })
    );
    let with_decline = operations(&offers, true).unwrap();
    assert_eq!(with_decline["anyOf"][0], only);
    assert_eq!(
        with_decline["anyOf"][1]["properties"],
        json!({DECLINE: {"const": true}})
    );
    assert_eq!(operations(&[], false), Err(RouteError::NothingOffered));
    assert_eq!(operations(&[], true).unwrap()["required"], json!([DECLINE]));
}

#[test]
fn the_description_names_each_choice_and_declining_only_when_offered() {
    let offers = offered(&snapshot());
    let text = describe(&offers, false);
    assert!(text.contains("\"60s\" = Every minute"), "{text}");
    assert!(text.contains("ExternalEffect"), "{text}");
    assert!(!text.contains(DECLINE), "{text}");
    assert!(describe(&offers, true).contains(DECLINE));
}

#[test]
fn a_decision_becomes_the_endpoint_s_payload_at_the_revision_read() {
    let mut route = Route::answering(accepted());
    let turned = run(cadence("300s"), false, &mut route).unwrap();
    assert_eq!(turned.outcome, Outcome::Accepted);
    assert_eq!(turned.decision.provider, "athanor.scripted");
    let [sent] = route.sent.as_slice() else {
        panic!("one invocation");
    };
    assert_eq!(sent.session, ProjectionSession("fixture:station".into()));
    assert_eq!(
        (sent.target, sent.intent.as_str()),
        (InstanceId(0), CADENCE)
    );
    assert_eq!(
        (sent.observed_epoch, sent.observed_revision),
        (SceneEpoch(4), Revision(9))
    );
    let values = std::collections::BTreeMap::from([("every".to_string(), "300s".to_string())]);
    assert_eq!(
        sent.payload,
        cadence_form()
            .compose_payload(CADENCE_SCHEMA, &values)
            .unwrap()
    );
}

#[test]
fn the_route_s_refusals_and_stale_replies_are_outcomes_not_successes() {
    let refusals = [
        Ok(CarrierResponseBody::Intent(IntentResult::Rejected {
            reason: "not granted".into(),
        })),
        Err(CarrierError::Refused("not granted".into())),
    ];
    for reply in refusals {
        let mut route = Route::answering(reply);
        let turned = run(cadence("60s"), false, &mut route).unwrap();
        assert_eq!(turned.outcome, Outcome::Refused("not granted".into()));
    }
    let mut route = Route::answering(Ok(CarrierResponseBody::Intent(IntentResult::stale(
        SceneEpoch(4),
        Revision(11),
    ))));
    assert_eq!(
        run(cadence("60s"), false, &mut route).unwrap().outcome,
        Outcome::Stale {
            epoch: SceneEpoch(4),
            revision: Revision(11),
        }
    );
}

#[test]
fn nothing_unoffered_reaches_the_route() {
    let unoffered = [
        // Advertised without a form.
        json!({"instance": 0, "intent": "station.refresh"}),
        // A form naming another schema.
        json!({"instance": 1, "intent": CADENCE, "values": {"every": "60s"}}),
        // Advertised twice on one instance.
        json!({"instance": 1, "intent": "station.reset", "values": {"every": "60s"}}),
        // Declining when the turn may not.
        json!({DECLINE: true}),
    ];
    for decision in unoffered {
        let mut route = Route::answering(accepted());
        assert!(
            matches!(
                run(decision.clone(), false, &mut route),
                Err(RouteError::NotOffered(_))
            ),
            "{decision}"
        );
        assert!(route.sent.is_empty(), "{decision}");
    }
    let mut route = Route::answering(accepted());
    assert!(matches!(
        run(cadence("5s"), false, &mut route),
        Err(RouteError::Payload(ActionFormError::InvalidChoice { .. }))
    ));
    assert!(route.sent.is_empty());
}

#[test]
fn a_turn_that_may_decline_declines_without_sending() {
    let mut route = Route::answering(accepted());
    let turned = run(json!({DECLINE: true}), true, &mut route).unwrap();
    assert_eq!(turned.outcome, Outcome::Declined);
    assert!(route.sent.is_empty());
}

#[test]
fn a_gone_session_is_an_error_and_a_failed_driver_sends_nothing() {
    let mut route = Route::answering(Err(CarrierError::Disconnected("gone".into())));
    assert_eq!(
        run(cadence("60s"), false, &mut route),
        Err(RouteError::Carrier(CarrierError::Disconnected(
            "gone".into()
        )))
    );
    let mut route = Route::answering(accepted());
    let failed = turn(
        &Scripted::new([]),
        &mut route,
        &snapshot(),
        &RouteTurn {
            context: "",
            may_decline: true,
            max_tokens: 64,
            cancelled: &|| false,
        },
    );
    assert!(matches!(failed, Err(RouteError::Decision(_))));
    assert!(route.sent.is_empty());
}

/// A real model chooses on the route (station-agent P1). Ignored: it needs the
/// pinned Qwen3-0.6B checkpoint and a discrete or integrated GPU.
///
/// `ESP_QWEN3_DIR=/path/to/Qwen3-0.6B cargo test --features route,workshop-model-gpu --lib a_model_chooses -- --ignored --nocapture`
#[cfg(feature = "workshop-model-gpu")]
#[test]
#[ignore = "needs the pinned Qwen3-0.6B checkpoint (ESP_QWEN3_DIR) and a discrete or integrated GPU"]
fn a_model_chooses_an_offered_action_and_its_decision_replays() {
    use sha2::{Digest as _, Sha256};
    let dir = std::path::PathBuf::from(std::env::var_os("ESP_QWEN3_DIR").expect("ESP_QWEN3_DIR"));
    let pinned = |name: &str, expected: &str| {
        let bytes = std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let actual: String = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(actual, expected, "{name} is not the pinned artifact");
        bytes
    };
    let model = distillery::decision::gpu_decider(
        &pinned(
            "config.json",
            "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
        ),
        &pinned(
            "tokenizer.json",
            "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        ),
        &pinned(
            "model.safetensors",
            "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
        ),
        "Qwen/Qwen3-0.6B",
        Some("<|im_end|>"),
        distillery::decision::chat_prompt(
            &pinned(
                "tokenizer_config.json",
                "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
            ),
            "You operate a household radio station through the actions it offers. Reply with \
             one JSON object."
                .into(),
            "The owner wants board 0 to report less often, to save airtime. Choose one action."
                .into(),
            json!({"enable_thinking": false}),
        )
        .unwrap(),
    )
    .unwrap();

    // A turn that may not decline must invoke an offered action, and the
    // route receives the endpoint's own payload for it.
    let mut route = Route::answering(accepted());
    let request = RouteTurn {
        context: "Board 0 reports every minute.",
        may_decline: false,
        max_tokens: 64,
        cancelled: &|| false,
    };
    let turned = turn(&model, &mut route, &snapshot(), &request).unwrap();
    eprintln!(
        "may not decline: decided {} in {} tokens: {:?}",
        turned.decision.value, turned.decision.tokens, turned.outcome
    );
    assert!(turned.decision.session.is_some());
    assert_eq!(turned.outcome, Outcome::Accepted);
    let [sent] = route.sent.as_slice() else {
        panic!("one invocation");
    };
    assert_eq!((sent.target, sent.intent.as_str()), (InstanceId(0), CADENCE));

    // A turn that may decline either declines or invokes; either is recorded.
    let mut route = Route::answering(accepted());
    let declinable = RouteTurn {
        may_decline: true,
        ..request
    };
    let turned = turn(&model, &mut route, &snapshot(), &declinable).unwrap();
    eprintln!(
        "may decline: decided {} in {} tokens: {:?}",
        turned.decision.value, turned.decision.tokens, turned.outcome
    );
    assert!(matches!(
        turned.outcome,
        Outcome::Accepted | Outcome::Declined
    ));
    assert_eq!(
        route.sent.len(),
        usize::from(turned.outcome == Outcome::Accepted)
    );

    // The same operations decided again keep their checkpoint, which replays.
    let offers = offered(&snapshot());
    let schema = operations(&offers, true).unwrap();
    let context = format!("{}\n\n{}", request.context, describe(&offers, true));
    let decided = model.decide(&context, &schema, 64).unwrap();
    assert_eq!(
        decided.value, turned.decision.value,
        "greedy decoding is repeatable"
    );
    let replayed = model.replay(&schema, &decided.checkpoint).unwrap();
    assert_eq!(replayed.value, decided.value);
}

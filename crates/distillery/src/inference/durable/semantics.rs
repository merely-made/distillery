// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! The markers an entry carries for readers that must refuse it rather than
//! misread it (inkling-body D50). An entry holds a list: what its recall or
//! images need, and `acceptance/rejection-v1` when the run's tokens came by
//! rejection sampling. No marker is left out; one marker is written as the
//! single string older entries hold, so an entry that needs no new marker
//! keeps its bytes and older readers still read it; two or more are a list,
//! which older readers refuse.

use esp::infer::Acceptance;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::super::{RunRecord, recall};

pub(super) const IMAGES: &str = "images/v1";
pub(super) const REJECTION: &str = "acceptance/rejection-v1";

const KNOWN: [&str; 10] = [
    "recall/v1",
    IMAGES,
    REJECTION,
    "recall/published-v1",
    "recall/claim-support-v1",
    "recall/requested-facts-v1",
    "recall/constrained-answer-v1",
    "recall/requested-fact-set-v1",
    "recall/candidate-review-v1",
    "recall/quoted-candidate-review-v1",
];

/// An entry's required-semantics markers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Markers(pub(super) Vec<String>);

impl Markers {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[cfg(test)]
    pub(super) fn of(markers: &[&str]) -> Self {
        Self(markers.iter().map(|m| (*m).to_string()).collect())
    }

    fn sorted(&self) -> Vec<&str> {
        let mut out: Vec<&str> = self.0.iter().map(String::as_str).collect();
        out.sort_unstable();
        out
    }

    /// Refuse a marker this reader does not know, and, beside a full
    /// record, any list other than the one the record needs.
    pub(super) fn check(&self, record: Option<&RunRecord>) -> Result<(), String> {
        if self.0.iter().any(|m| !KNOWN.contains(&m.as_str())) {
            return Err("unsupported inference checkpoint semantics".into());
        }
        if record.is_some_and(|record| required(record).sorted() != self.sorted()) {
            return Err("checkpoint recall semantics do not match its retained inputs".into());
        }
        Ok(())
    }
}

impl Serialize for Markers {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0.as_slice() {
            [one] => serializer.serialize_str(one),
            many => many.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for Markers {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Form {
            One(String),
            Many(Vec<String>),
        }
        Ok(Self(match Option::<Form>::deserialize(deserializer)? {
            None => Vec::new(),
            Some(Form::One(one)) => vec![one],
            Some(Form::Many(many)) => many,
        }))
    }
}

/// Whether the run's tokens come by rejection sampling: the rule its
/// checkpoint names, or before any checkpoint the rule its request asks for.
fn rejection(record: &RunRecord) -> bool {
    match &record.checkpoint {
        Some(cp) => cp.acceptance == Acceptance::Rejection,
        None => record.request.acceptance == Some(Acceptance::Rejection),
    }
}

/// The markers `record` needs.
pub(super) fn required(record: &RunRecord) -> Markers {
    let mut out: Vec<String> = base(record).into_iter().map(str::to_string).collect();
    if rejection(record) {
        out.push(REJECTION.into());
    }
    Markers(out)
}

/// The marker a record needed before D50: images, else what its recall
/// needs. Images are kept as size and hash; a reader that does not know that
/// must refuse the entry rather than run or replay it without them.
fn base(record: &RunRecord) -> Option<&'static str> {
    if !record.request.images.is_empty() {
        return Some(IMAGES);
    }
    let recall = record.view.recall.as_ref();
    let contract = recall.and_then(|r| r.answer_contract.as_ref());
    if contract.is_some_and(|c| c.method == "distillery.quoted-review/v7") {
        Some("recall/quoted-candidate-review-v1")
    } else if contract.is_some_and(|c| c.method == "distillery.candidate-review/v6") {
        Some("recall/candidate-review-v1")
    } else if contract.and_then(|c| c.requested_facts.as_ref()).is_some() {
        Some("recall/requested-fact-set-v1")
    } else if record.request.output_grammar.is_some() {
        Some("recall/constrained-answer-v1")
    } else if contract.is_some() {
        Some("recall/requested-facts-v1")
    } else if recall.is_some_and(|e| e.answer_format == recall::AnswerFormat::ClaimSupportV1) {
        Some("recall/claim-support-v1")
    } else if recall.is_some_and(|e| e.owner.is_some()) {
        Some("recall/published-v1")
    } else if recall.is_some() || !record.request.context.is_empty() {
        Some("recall/v1")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::*;
    use super::super::{Delta, PersonaRunJournal, check_answer_contract};
    use super::*;
    use esp::infer::provider::GenerationCheckpoint;
    use esp::infer::{Image, PixelFormat};
    use mesh::{MeshAuthor, Writers};
    use muniment::MemoryBackend;
    use personae::Ed25519Keypair;

    fn record(images: bool, rule: Option<Acceptance>) -> RunRecord {
        let mut request = GenerationRequest { prompt: "q".into(), temperature: 0.8, seed: Some(4), ..Default::default() };
        if images {
            request.images = vec![Image::new(2, 1, PixelFormat::Rgb, vec![1, 2, 3, 4, 5, 6]).unwrap().record()];
        }
        let checkpoint = rule.map(|acceptance| GenerationCheckpoint {
            placements: Vec::new(),
            session: None,
            request: request.clone(),
            prompt_ids: vec![1],
            token_ids: vec![3, 4, 5],
            draws: 3,
            acceptance,
            step_start: (acceptance == Acceptance::Rejection).then_some(1),
            text: String::new(),
            complete: false,
        });
        RunRecord {
            weight_format: None,
            view: RunV1 {
                run: "run".into(),
                question: "q".into(),
                state: RunStateV1::Paused,
                text: String::new(),
                error: None,
                session: None,
                tokens: 3,
                continuations: Vec::new(),
                recall: None,
            },
            actor_id: 0,
            request,
            checkpoint,
            continuations: Vec::new(),
            pause_reason: Some("user".into()),
            executing: false,
        }
    }

    fn delta(record: &RunRecord) -> Delta {
        Delta {
            required_semantics: required(record),
            parent: None,
            record: Some(record.clone()),
            tokens: vec![],
            text: String::new(),
            draws: 0,
            step_start: None,
            complete: false,
            state: RunStateV1::Paused,
            evidence: None,
            evidence_schema: None,
            answer_support: None,
        }
    }

    /// Neither, images, rejection and both: the markers each needs, their
    /// written form, and a trip through the journal.
    #[test]
    fn markers_for_images_rejection_both_and_neither_round_trip() {
        let none = serde_json::Value::Null;
        for (images, rule, want, written) in [
            (false, Some(Acceptance::Exact), vec![], none.clone()),
            (true, Some(Acceptance::Off), vec![IMAGES], serde_json::json!(IMAGES)),
            (false, Some(Acceptance::Rejection), vec![REJECTION], serde_json::json!(REJECTION)),
            (true, Some(Acceptance::Rejection), vec![IMAGES, REJECTION], serde_json::json!([IMAGES, REJECTION])),
            // Before any checkpoint the request's own rule counts.
            (false, None, vec![], none.clone()),
        ] {
            let mut record = record(images, rule);
            let label = format!("images {images} rule {rule:?}");
            assert_eq!(required(&record), Markers::of(&want), "{label}");
            let entry = delta(&record);
            entry.check_semantics().unwrap();
            let json = serde_json::to_value(&entry).unwrap();
            assert_eq!(json.get("required_semantics").unwrap_or(&none), &written, "{label}");
            let back: Delta = serde_json::from_value(json).unwrap();
            assert_eq!(back.required_semantics, entry.required_semantics);
            back.check_semantics().unwrap();

            let journal = PersonaRunJournal::new(MemoryBackend::new(), [7; 32], MeshAuthor::in_process(&Ed25519Keypair::from_seed([2; 32])), [0x11; 32], Writers::default(), "a".into(), [9; 32]);
            journal.append(&record).unwrap();
            let loaded = journal.load().unwrap().remove(0);
            assert_eq!(loaded.checkpoint, record.checkpoint, "{label}");
            if rule.is_none() {
                record.request.acceptance = Some(Acceptance::Rejection);
                assert_eq!(required(&record), Markers::of(&[REJECTION]));
            }
        }
    }

    /// An entry written before the list reads as it did; a reader from before
    /// refuses an entry that needs rejection.
    #[test]
    fn old_entries_read_and_old_readers_refuse_rejection() {
        let imaged = record(true, Some(Acceptance::Off));
        let mut json = serde_json::to_value(delta(&imaged)).unwrap();
        assert_eq!(json["required_semantics"], IMAGES, "one marker keeps the old form");
        let old: Delta = serde_json::from_value(json.clone()).unwrap();
        old.check_semantics().unwrap();
        json.as_object_mut().unwrap().remove("required_semantics");
        let plain: Delta = serde_json::from_value(json.clone()).unwrap();
        assert!(plain.required_semantics.is_empty());
        assert!(plain.check_semantics().is_err(), "the images still need their marker");
        json["required_semantics"] = serde_json::Value::Null;
        assert!(serde_json::from_value::<Delta>(json).unwrap().required_semantics.is_empty());

        // The reader before D50: one optional string from a fixed set.
        #[derive(Deserialize)]
        #[allow(dead_code)]
        struct Legacy {
            required_semantics: Option<String>,
        }
        let legacy_known = |json: &serde_json::Value| {
            serde_json::from_value::<Legacy>(json.clone()).ok().and_then(|l| l.required_semantics).is_some_and(|m| m == IMAGES || m.starts_with("recall/"))
        };
        assert!(legacy_known(&serde_json::to_value(delta(&imaged)).unwrap()));
        for rejected in [record(false, Some(Acceptance::Rejection)), record(true, Some(Acceptance::Rejection))] {
            assert!(!legacy_known(&serde_json::to_value(delta(&rejected)).unwrap()));
        }
    }

    /// A run paused inside a rejection step and reloaded from the store,
    /// through token entries, keeps where the step began.
    #[test]
    fn a_step_start_survives_token_entries_and_a_reload() {
        let journal = PersonaRunJournal::new(MemoryBackend::new(), [7; 32], MeshAuthor::in_process(&Ed25519Keypair::from_seed([2; 32])), [0x11; 32], Writers::default(), "a".into(), [9; 32]);
        let mut record = record(false, Some(Acceptance::Rejection));
        record.view.state = RunStateV1::Running;
        journal.append(&record).unwrap();
        for (tokens, start) in [(vec![3, 4, 5, 6, 7], Some(4)), (vec![3, 4, 5, 6, 7, 8], None)] {
            let cp = record.checkpoint.as_mut().unwrap();
            (cp.token_ids, cp.step_start, cp.draws) = (tokens.clone(), start, tokens.len() as u64);
            journal.append(&record).unwrap();
            let reopened = PersonaRunJournal::new(journal.store.backend().clone(), [7; 32], MeshAuthor::in_process(&Ed25519Keypair::from_seed([2; 32])), [0x11; 32], Writers::default(), "a".into(), [9; 32]);
            let loaded = reopened.load().unwrap().remove(0);
            let cp = loaded.checkpoint.as_ref().unwrap();
            assert_eq!((&cp.token_ids, cp.step_start, cp.acceptance), (&tokens, start, Acceptance::Rejection));
        }
        let ops = pollster::block_on(journal.operations()).unwrap();
        let entries: Vec<Delta> = ops.iter().map(|op| journal.decode(op).unwrap()).collect();
        assert!(entries.iter().any(|d| d.record.is_none() && d.step_start == Some(4)), "a token entry carries the start");
        assert!(entries.iter().all(|d| d.required_semantics == Markers::of(&[REJECTION])));
    }

    #[test]
    fn unknown_missing_or_extra_markers_are_refused() {
        let record = record(true, Some(Acceptance::Rejection));
        let mut entry = delta(&record);
        for markers in [&["future/v9"][..], &[IMAGES, "future/v9"], &[IMAGES], &[REJECTION], &[IMAGES, REJECTION, "recall/v1"]] {
            entry.required_semantics = Markers::of(markers);
            assert!(entry.check_semantics().is_err(), "{markers:?}");
        }
        // Order does not matter.
        entry.required_semantics = Markers::of(&[REJECTION, IMAGES]);
        entry.check_semantics().unwrap();
        // A token entry, with no record, needs only known markers.
        entry.record = None;
        entry.required_semantics = Markers::of(&["future/v9"]);
        assert!(entry.check_semantics().is_err());
        entry.required_semantics = Markers::of(&[REJECTION]);
        entry.check_semantics().unwrap();
    }

    #[test]
    fn a_checkpoint_whose_rule_differs_from_its_request_is_refused() {
        let mut record = record(false, Some(Acceptance::Rejection));
        record.request.acceptance = Some(Acceptance::Rejection);
        assert!(check_answer_contract(&record).unwrap_err().contains("acceptance"));
        record.checkpoint.as_mut().unwrap().request.acceptance = Some(Acceptance::Rejection);
        check_answer_contract(&record).unwrap();
    }
}

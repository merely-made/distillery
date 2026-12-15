// Copyright 2026 Mark Alan Boykin
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

//! Persistent, owner-scoped evidence briefs. The owner supplies retained bytes,
//! current authority and time. Servitor alone reduces the recorded run events;
//! this module supplies neither a scheduler nor destination-write authority.
//!
//! A returned dispatch is recorded intent, not dispatch permission. After each
//! await the embedding owner must recheck its source/custody gate before handing
//! the captured bytes to a worker. Destination adapters must atomically join
//! the acceptance operation ledger to their actual product mutation and return
//! a durable receipt. This module deliberately cannot turn a handoff into one.

use crate::alembic::workshop::*;
use muniment::{Backend, WriteOp};
use serde::{Deserialize, Serialize};
use servitor::{AuthorityProvider, Cap, Mode, RunEvent, RunPhase, RunReducer};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// The brief artifact's shape.
const SCHEMA: u32 = 1;
/// The persisted installation record's shape. 2: the journal keeps token
/// reservations, a driver's identity and usage, and failed turns.
const RECORD_SCHEMA: u32 = 2;
const MAX_RECORD: usize = 1024 * 1024;
const MAX_RUNS: usize = 32;
const DEADLINE: u64 = 30_000;
/// A run without a decision driver: three steps, no tokens, no failures.
/// A run with one gets [`model_limits`] instead (decision-driver D15).
pub const LIMITS: Limits = Limits {
    decisions: 3,
    tool_calls: 2,
    tokens: 0,
    elapsed_ms: DEADLINE,
    consecutive_failures: 0,
};

/// A run whose proposing step is a decision driver's turn, capped at
/// `max_tokens` (decision-driver D12, D13, D15): one retry of that step, each
/// attempt counting as a decision and reserving the cap, so the token limit
/// is twice the cap. `None` when the cap is zero or the limit overflows.
pub fn model_limits(max_tokens: u64) -> Option<Limits> {
    Some(Limits {
        decisions: 4,
        consecutive_failures: 2,
        tokens: max_tokens.checked_mul(2).filter(|_| max_tokens > 0)?,
        ..LIMITS
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Invalid(&'static str),
    Unauthorized,
    Inactive,
    ActiveRun(u64),
    Missing,
    Conflict,
    Budget,
    Review,
    Stale,
    Store(String),
    Run(servitor::RunError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "evidence brief: {self:?}")
    }
}
impl std::error::Error for Error {}
impl From<servitor::RunError> for Error {
    fn from(value: servitor::RunError) -> Self {
        Self::Run(value)
    }
}

fn hash(bytes: &[u8]) -> Digest {
    *blake3::hash(bytes).as_bytes()
}
fn encoded<T: Serialize>(value: &T) -> Result<Vec<u8>, Error> {
    serde_json::to_vec(value).map_err(|_| Error::Invalid("record encoding"))
}
fn digest<T: Serialize>(value: &T) -> Digest {
    hash(&serde_json::to_vec(value).expect("bounded concrete record serializes"))
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn definition() -> Digest {
    hash(b"mere.alembic.evidence-brief.v1/retained-djot/three-steps")
}

/// The adapter must first authorize this exact retained version and classify
/// its bytes. This function checks UTF-8 selectors, not the owner's authority.
pub fn capture(source: Source, retained: &str, public: bool) -> Result<Passage, Error> {
    if !public {
        return Err(Error::Invalid("private storage is not qualified"));
    }
    capture_classified(source, retained, public)
}

/// Private capture is explicit and requires the owner's live protected store.
/// This is not source admission: the host still authorizes the exact version.
#[cfg(feature = "workshop-sealed")]
pub fn capture_private(
    source: Source,
    retained: &str,
    protection: &dyn crate::workshop_seal::Protection,
) -> Result<Passage, Error> {
    let epoch = protection.epoch().ok_or(Error::Unauthorized)?;
    let passage = capture_classified(source, retained, false)?;
    if protection.epoch() != Some(epoch) {
        return Err(Error::Unauthorized);
    }
    Ok(passage)
}

fn capture_classified(mut source: Source, retained: &str, public: bool) -> Result<Passage, Error> {
    let start = usize::try_from(source.start).map_err(|_| Error::Invalid("selector"))?;
    let end = usize::try_from(source.end).map_err(|_| Error::Invalid("selector"))?;
    let text = retained
        .get(start..end)
        .ok_or(Error::Invalid("UTF-8 selector"))?;
    if text.is_empty() || text.len() > 2048 {
        return Err(Error::Invalid("passage size"));
    }
    source.content_digest = hash(retained.as_bytes());
    Ok(Passage {
        source,
        text: text.into(),
        text_digest: hash(text.as_bytes()),
        public,
    })
}

fn owner_valid(owner: &Owner) -> bool {
    [&owner.host, &owner.workspace, &owner.session]
        .iter()
        .all(|part| !part.is_empty() && part.len() <= 256)
}

fn validate(owner: &Owner, passages: &[Passage]) -> Result<(), Error> {
    if passages.iter().any(|passage| !passage.public) {
        return Err(Error::Invalid("private storage is not qualified"));
    }
    validate_shape(owner, passages)
}

fn validate_shape(owner: &Owner, passages: &[Passage]) -> Result<(), Error> {
    if !owner_valid(owner) || !(2..=4).contains(&passages.len()) {
        return Err(Error::Invalid("owner or selection count"));
    }
    let mut metadata = 0;
    let mut bytes = 0;
    for passage in passages {
        let source = &passage.source;
        if &source.owner != owner {
            return Err(Error::Invalid("source owner/session"));
        }
        if source.resource.is_empty()
            || source.version.is_empty()
            || source.title.is_empty()
            || source.end.checked_sub(source.start) != Some(passage.text.len() as u64)
            || passage.text.is_empty()
            || passage.text.len() > 2048
            || hash(passage.text.as_bytes()) != passage.text_digest
        {
            return Err(Error::Invalid("passage identity, selector or digest"));
        }
        metadata += encoded(source)?.len();
        bytes += passage.text.len();
    }
    if metadata > 4096 || bytes > 8192 {
        return Err(Error::Invalid("selection bounds"));
    }
    Ok(())
}

/// Versioned semantic operation scopes. Their hashes identify exact arguments;
/// they do not grant themselves. The host supplies the AuthorityProvider.
pub fn read_cap(source: &Source) -> Cap {
    Cap::scope(&format!(
        "alembic/v1/{}/sources/{}",
        hex(&digest(&source.owner)),
        hex(&digest(source))
    ))
    .expect("hex scope is valid")
}
pub fn proposal_cap(owner: &Owner, installation: [u8; 16]) -> Cap {
    Cap::scope(&format!(
        "alembic/v1/{}/installations/{}/proposals",
        hex(&digest(owner)),
        hex(&installation)
    ))
    .expect("hex scope is valid")
}
pub fn destination_cap(destination: &Destination) -> Cap {
    Cap::scope(&format!(
        "alembic/v1/{}/graphs/{}",
        hex(&digest(&destination.owner)),
        hex(&digest(&destination.graph))
    ))
    .expect("hex scope is valid")
}

/// Necessary checks immediately before the owner dispatches acceptance,
/// including after persistence awaits. The destination still checks its live
/// graph revision and custody policy and owns the atomic operation ledger.
/// Expiry never hides an already committed receipt; reconciliation may query
/// that ledger after the dispatch deadline.
pub fn revalidate_acceptance(
    acceptance: &Acceptance,
    human: [u8; 32],
    authority: &impl AuthorityProvider,
    now: u64,
) -> Result<(), Error> {
    if human != acceptance.human
        || !authority.covers(
            servitor::Subject(human),
            &destination_cap(&acceptance.destination),
            Mode::Write,
        )
    {
        return Err(Error::Unauthorized);
    }
    if now < acceptance.requested_at_ms || now >= acceptance.deadline_at_ms {
        return Err(Error::Budget);
    }
    Ok(())
}
fn requirements(owner: &Owner, id: [u8; 16], sources: &[Passage]) -> Vec<(Cap, Mode)> {
    let mut required: Vec<_> = sources
        .iter()
        .map(|p| (read_cap(&p.source), Mode::Read))
        .collect();
    required.push((proposal_cap(owner, id), Mode::Write));
    required
}

fn title_text(text: &str) -> String {
    // Preserve labels as literal inline text, including newlines and punctuation.
    text.chars()
        .flat_map(|c| {
            if c == '\n' || c == '\r' {
                vec![' ']
            } else if c.is_ascii_punctuation() {
                vec!['\\', c]
            } else {
                vec![c]
            }
        })
        .collect()
}

pub(crate) fn proposal(id: [u8; 16], run: u64, sources: &[Passage]) -> Result<Proposal, Error> {
    let mut djot = String::from("# Evidence brief\n\n");
    for (index, passage) in sources.iter().enumerate() {
        djot.push_str(&format!(
            "## {}. {}\n\n",
            index + 1,
            title_text(&passage.source.title)
        ));
        // A literal code block inside the quotation prevents retained Djot from
        // injecting links/structure; a longer fence handles embedded backticks.
        let fence = "`".repeat(
            3.max(
                passage
                    .text
                    .split(|c| c != '`')
                    .map(str::len)
                    .max()
                    .unwrap_or(0)
                    + 1,
            ),
        );
        djot.push_str(&format!("> {fence}\n"));
        for line in passage.text.split('\n') {
            djot.push_str(&format!("> {line}\n"));
        }
        djot.push_str(&format!(
            "> {fence}\n\n[Open retained source {}](alembic-source:{})\n\n",
            index + 1,
            hex(&digest(&passage.source))
        ));
    }
    if djot.len() > 16_384 {
        return Err(Error::Invalid("brief size"));
    }
    let mut value = Proposal {
        schema: SCHEMA,
        definition: definition(),
        installation: id,
        run,
        sources: sources.to_vec(),
        djot,
        digest: [0; 32],
    };
    value.digest = digest(&value);
    Ok(value)
}

/// A brief `proposal` builds from at least two distinct passages of `inputs`,
/// in any order (decision-driver D11): a body may choose and order what the
/// owner selected, never add to it or alter the text.
fn drawn_from(candidate: &Proposal, id: [u8; 16], run: u64, inputs: &[Passage]) -> bool {
    let sources = &candidate.sources;
    (2..=inputs.len()).contains(&sources.len())
        && sources
            .iter()
            .enumerate()
            .all(|(at, passage)| inputs.contains(passage) && !sources[..at].contains(passage))
        && proposal(id, run, sources).is_ok_and(|built| &built == candidate)
}

/// Resolve only references contained in this immutable proposal. The source
/// owner must authorize and open this exact version; there is no latest-version
/// fallback and this function never acquires content.
pub fn citation_source(proposed: &Proposal, reference: &str) -> Result<Source, Error> {
    if proposed != &proposal(proposed.installation, proposed.run, &proposed.sources)? {
        return Err(Error::Invalid("proposal integrity"));
    }
    let token = reference
        .strip_prefix("alembic-source:")
        .ok_or(Error::Invalid("citation route"))?;
    proposed
        .sources
        .iter()
        .find(|p| hex(&digest(&p.source)) == token)
        .map(|p| p.source.clone())
        .ok_or(Error::Invalid("citation route"))
}

/// Validate the exact immutable public proposal before a product owner admits
/// its acceptance. Integrity does not supply read or destination authority.
pub fn validate_proposal(proposed: &Proposal) -> Result<(), Error> {
    let owner = &proposed
        .sources
        .first()
        .ok_or(Error::Invalid("selection"))?
        .source
        .owner;
    validate(owner, &proposed.sources)?;
    if proposed != &proposal(proposed.installation, proposed.run, &proposed.sources)? {
        return Err(Error::Invalid("proposal integrity"));
    }
    Ok(())
}

/// Validate a mixed/private immutable proposal; storage and disclosure still
/// require the owner's qualified protection and live source/custody gates.
#[cfg(feature = "workshop-sealed")]
pub fn validate_private_proposal(proposed: &Proposal) -> Result<(), Error> {
    if proposed.sources.iter().all(|passage| passage.public) {
        return Err(Error::Invalid("private proposal requires private input"));
    }
    let owner = &proposed
        .sources
        .first()
        .ok_or(Error::Invalid("selection"))?
        .source
        .owner;
    validate_shape(owner, &proposed.sources)?;
    if proposed != &proposal(proposed.installation, proposed.run, &proposed.sources)? {
        return Err(Error::Invalid("proposal integrity"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Lifecycle {
    Active,
    Paused,
    Revoked,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Binding {
    id: [u8; 16],
    subject: [u8; 32],
    revision: Digest,
    generation: u64,
    lifecycle: Lifecycle,
}
impl Binding {
    fn servitor(&self) -> servitor::ResidentBinding {
        servitor::ResidentBinding {
            id: servitor::ResidentId(self.id),
            subject: servitor::Subject(self.subject),
            revision: servitor::BodyRevision(self.revision),
            generation: self.generation,
            lifecycle: match self.lifecycle {
                Lifecycle::Active => servitor::Lifecycle::Active,
                Lifecycle::Paused => servitor::Lifecycle::Paused,
                Lifecycle::Revoked => servitor::Lifecycle::Revoked,
            },
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Entry {
    Intent {
        correlation: Correlation,
        at: u64,
        /// Tokens charged at intent; nonzero only at the proposing step (D12).
        reserved: u64,
    },
    Result {
        correlation: Correlation,
        at: u64,
        completed: bool,
        /// The decision driver behind a proposing step's result, if any.
        model: Option<turn::ModelUse>,
    },
    /// A decision-driver turn that failed or was refused (D13). Whether the
    /// reducer reads it as retryable follows from the run's failure limit.
    Failed {
        correlation: Correlation,
        at: u64,
        reason: String,
    },
    Interrupted(u64),
    Paused(u64),
    Resumed(u64),
    Cancelled(u64),
    Budget(u64),
}
fn correlation(c: Correlation) -> servitor::Correlation {
    servitor::Correlation {
        run_id: servitor::RunId(c.run),
        step: c.step,
        attempt: c.attempt,
        generation: c.generation,
    }
}
fn wire(c: servitor::Correlation) -> Correlation {
    Correlation {
        run: c.run_id.0,
        step: c.step,
        attempt: c.attempt,
        generation: c.generation,
    }
}
fn tool_calls(step: u64) -> u64 {
    u64::from(step != 1)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    id: u64,
    admitted: Binding,
    started: u64,
    limits: Limits,
    inputs: Vec<Passage>,
    entries: Vec<Entry>,
    candidate: Option<Proposal>,
    proposal: Option<Proposal>,
    review: Review,
}
impl Run {
    fn replay(&self, owner: &Owner) -> Result<RunReducer, Error> {
        let mut reducer = RunReducer::new(servitor::RunHeader {
            id: servitor::RunId(self.id),
            started_at_ms: self.started,
            limits: servitor::RunLimits {
                decisions: self.limits.decisions,
                tool_calls: self.limits.tool_calls,
                tokens: self.limits.tokens,
                elapsed_ms: self.limits.elapsed_ms,
                consecutive_failures: self.limits.consecutive_failures,
            },
            ticket: servitor::RunTicket {
                binding: self.admitted.servitor(),
                trigger: servitor::Trigger::Manual,
                required: requirements(owner, self.admitted.id, &self.inputs),
            },
        })?;
        // A model run's per-turn cap, or none for a model-free run (D15).
        let cap = turn::cap(&self.limits)?;
        // The reservation of the intent a result answers (D12).
        let mut reserved = 0;
        for entry in &self.entries {
            let since = |at: u64| at.checked_sub(reducer.last_at_ms()).ok_or(Error::Stale);
            let event = match entry {
                &Entry::Intent {
                    correlation: c,
                    at,
                    reserved: r,
                } => {
                    if r != turn::reservation(cap, c.step) {
                        return Err(Error::Invalid("token reservation"));
                    }
                    reserved = r;
                    RunEvent::IntentRecorded {
                        correlation: correlation(c),
                        effect: servitor::Effect {
                            kind: servitor::EffectKind::ReadOnly,
                            operation: c.step,
                        },
                        usage: servitor::Usage {
                            decisions: 1,
                            tool_calls: tool_calls(c.step),
                            tokens: r,
                            elapsed_ms: since(at)?,
                            ..Default::default()
                        },
                        at_ms: at,
                    }
                },
                Entry::Result {
                    correlation: c,
                    at,
                    completed,
                    model,
                } => {
                    if model
                        .as_ref()
                        .is_some_and(|m| cap.is_none() || !m.fits(c.step, reserved))
                    {
                        return Err(Error::Invalid("model usage"));
                    }
                    RunEvent::ResultRecorded {
                        correlation: correlation(*c),
                        result: if *completed {
                            servitor::ResultKind::Completed
                        } else {
                            servitor::ResultKind::Progress
                        },
                        // Tokens were charged in full at intent; the actual
                        // count is kept in the entry, never charged twice.
                        usage: servitor::Usage {
                            elapsed_ms: since(*at)?,
                            ..Default::default()
                        },
                        at_ms: *at,
                    }
                },
                Entry::Failed {
                    correlation: c,
                    at,
                    reason,
                } if cap.is_some() => {
                    turn::failed_event(&reducer, &self.limits, *c, *at, reason)?
                },
                Entry::Failed { .. } => return Err(Error::Invalid("failed turn")),
                &Entry::Interrupted(at) => RunEvent::Interrupted { at_ms: at },
                &Entry::Paused(at) => RunEvent::Paused { at_ms: at },
                &Entry::Resumed(at) => RunEvent::Resumed { at_ms: at },
                &Entry::Cancelled(at) => RunEvent::CancellationRequested { at_ms: at },
                &Entry::Budget(at) => RunEvent::BudgetExhausted { at_ms: at },
            };
            reducer.apply(event)?;
        }
        Ok(reducer)
    }
    fn push(&mut self, owner: &Owner, entry: Entry) -> Result<(), Error> {
        self.entries.push(entry);
        self.replay(owner)?;
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: u32,
    owner: Owner,
    binding: Binding,
    dissolved: bool,
    runs: Vec<Run>,
}

impl Record {
    fn projected_size(&self) -> Result<usize, Error> {
        let mut size = encoded(self)?.len();
        for run in &self.runs {
            let active = !matches!(run.replay(&self.owner)?.phase(), RunPhase::Terminal(_));
            if active {
                let proposal_size =
                    encoded(&proposal(self.binding.id, run.id, &run.inputs)?)?.len();
                if run.candidate.is_none() {
                    size += proposal_size;
                }
                if run.proposal.is_none() {
                    size += proposal_size;
                }
            }
            // Reserve the bounded acceptance/receipt envelope while review is
            // unresolved. Filling the store with new work cannot consume the
            // space needed to record an existing operation's resolution.
            if active
                || matches!(
                    run.review,
                    Review::AwaitingReview | Review::Applying(_) | Review::Reconciling(_)
                )
            {
                size += 16_384usize.saturating_sub(encoded(&run.review)?.len());
            }
        }
        Ok(size)
    }
}

/// One installation in one owner's transactional store. Reopening this handle
/// reads persisted state; no in-memory cache is an authority or a durability ack.
pub struct Workshop<B> {
    backend: B,
    owner: Owner,
    id: [u8; 16],
    key: String,
    protection: Option<Arc<dyn crate::workshop_seal::Protection>>,
}

/// Native transactional futures require a shared backend; browser backends
/// retain Muniment's `?Send` contract and stay on their owning event loop.
#[cfg(not(target_arch = "wasm32"))]
pub trait WorkshopBackend: Backend + Sync {}
#[cfg(not(target_arch = "wasm32"))]
impl<B: Backend + Sync> WorkshopBackend for B {}
#[cfg(target_arch = "wasm32")]
pub trait WorkshopBackend: Backend {}
#[cfg(target_arch = "wasm32")]
impl<B: Backend> WorkshopBackend for B {}

impl<B: WorkshopBackend> Workshop<B> {
    /// Refuse a caller that names a different subject for this installation.
    pub async fn validate_installed_subject(&self, subject: [u8; 32]) -> Result<(), Error> {
        let (_, record) = self.load().await?;
        if record.binding.subject != subject {
            return Err(Error::Unauthorized);
        }
        Ok(())
    }

    /// Return the installed run's bounded captured inputs to its owning driver.
    /// This does not authorize source disclosure; the caller rechecks its gate.
    pub async fn run_inputs(&self, id: u64) -> Result<Vec<Passage>, Error> {
        let (_, record) = self.load().await?;
        Ok(record
            .runs
            .iter()
            .find(|r| r.id == id)
            .ok_or(Error::Missing)?
            .inputs
            .clone())
    }

    /// Recheck the binding and authority after intent persistence and before
    /// handing captured bytes to the worker. This observes no new effect.
    pub async fn dispatch_authorized(
        &self,
        dispatch: &Dispatch,
        authority: &impl AuthorityProvider,
    ) -> Result<bool, Error> {
        let (_, record) = self.load().await?;
        if record.dissolved {
            return Ok(false);
        }
        let run = record
            .runs
            .iter()
            .find(|r| r.id == dispatch.correlation.run)
            .ok_or(Error::Missing)?;
        let reducer = run.replay(&self.owner)?;
        let issued = run.entries.iter().rev().find_map(|entry| match entry {
            Entry::Intent {
                correlation, at, ..
            } if *correlation == dispatch.correlation => Some(*at),
            _ => None,
        });
        Ok(
            matches!(reducer.phase(), RunPhase::Awaiting { correlation: c, .. } if c == correlation(dispatch.correlation))
                && dispatch.installation == self.id
                && dispatch.protected == self.protection.is_some()
                && dispatch.inputs == run.inputs
                && dispatch.candidate == run.candidate
                && Some(dispatch.issued_at_ms) == issued
                && run.started.checked_add(run.limits.elapsed_ms) == Some(dispatch.deadline_at_ms)
                && servitor::revalidate(
                    reducer.ticket(),
                    &record.binding.servitor(),
                    authority,
                    &[],
                )
                .is_ok(),
        )
    }
    pub fn new(backend: B, owner: Owner, id: [u8; 16]) -> Self {
        let key = format!("alembic/workshop/v1/{}/{}", hex(&digest(&owner)), hex(&id));
        Self {
            backend,
            owner,
            id,
            key,
            protection: None,
        }
    }

    /// A separate sealed namespace never upgrades or reinterprets a legacy
    /// plaintext journal. The owner supplies protection with live epoch checks.
    #[cfg(feature = "workshop-sealed")]
    pub fn new_sealed(
        backend: B,
        owner: Owner,
        id: [u8; 16],
        protection: Arc<dyn crate::workshop_seal::Protection>,
    ) -> Self {
        let mut workshop = Self::new(backend, owner, id);
        workshop.key = format!(
            "alembic/workshop/sealed/v1/{}/{}",
            hex(&digest(&workshop.owner)),
            hex(&id)
        );
        workshop.protection = Some(protection);
        workshop
    }

    fn protection_context(&self) -> Result<Vec<u8>, Error> {
        encoded(&("alembic-workshop-record-v1", &self.owner, self.id))
    }

    fn validate_inputs(&self, inputs: &[Passage]) -> Result<(), Error> {
        if self.protection.is_some() {
            validate_shape(&self.owner, inputs)
        } else {
            validate(&self.owner, inputs)
        }
    }

    async fn load(&self) -> Result<(Vec<u8>, Record), Error> {
        let bytes = self
            .backend
            .get(&self.key)
            .await
            .map_err(|e| Error::Store(e.to_string()))?
            .ok_or(Error::Missing)?;
        if bytes.len() > MAX_RECORD {
            return Err(Error::Invalid("record size"));
        }
        let clear = match &self.protection {
            Some(protection) => protection.open(&self.protection_context()?, &bytes)?,
            None => bytes.clone(),
        };
        let record: Record =
            serde_json::from_slice(&clear).map_err(|_| Error::Invalid("record schema"))?;
        if record.schema != RECORD_SCHEMA
            || record.owner != self.owner
            || record.binding.id != self.id
            || record.binding.revision != definition()
            || record.runs.len() > MAX_RUNS
        {
            return Err(Error::Invalid("installation schema or identity"));
        }
        for run in &record.runs {
            if run.admitted.id != self.id || run.admitted.revision != definition() {
                return Err(Error::Invalid("selected definition"));
            }
            self.validate_inputs(&run.inputs)?;
            // Exactly the model-free or a model-run profile (D15).
            turn::cap(&run.limits)?;
            let reducer = run.replay(&self.owner)?;
            if run
                .candidate
                .as_ref()
                .is_some_and(|p| !drawn_from(p, self.id, run.id, &run.inputs))
                || run.proposal.is_some() && run.proposal != run.candidate
            {
                return Err(Error::Invalid("persisted proposal integrity"));
            }
            let completed =
                reducer.phase() == RunPhase::Terminal(servitor::TerminalOutcome::Completed);
            if completed != run.proposal.is_some()
                || completed == (run.review == Review::Generating)
            {
                return Err(Error::Invalid("proposal disposition"));
            }
            let (acceptance, receipt) = match &run.review {
                Review::Applying(a) | Review::Reconciling(a) => (Some(a), None),
                Review::Added {
                    acceptance,
                    receipt,
                } => (Some(acceptance), Some(receipt)),
                _ => (None, None),
            };
            if let Some(a) = acceptance {
                // An acceptance names the brief that was reviewed.
                let Some(reviewed) = run.proposal.as_ref() else {
                    return Err(Error::Invalid("acceptance integrity"));
                };
                if a.operation
                    != digest(&(
                        "alembic-acceptance-v1",
                        &self.owner,
                        self.id,
                        run.id,
                        reviewed.digest,
                    ))
                    || a.installation != self.id
                    || a.run != run.id
                    || a.proposal != reviewed.digest
                    || a.proposing_subject != run.admitted.subject
                    || a.destination.owner != self.owner
                    || a.destination.graph.is_empty()
                    || a.destination.revision.is_empty()
                    || a.deadline_at_ms.checked_sub(a.requested_at_ms) != Some(DEADLINE)
                {
                    return Err(Error::Invalid("acceptance integrity"));
                }
                if let Some(r) = receipt {
                    if r.operation != a.operation
                        || r.proposal != a.proposal
                        || r.destination != a.destination
                        || r.resource.is_empty()
                        || r.storage_witness.is_empty()
                    {
                        return Err(Error::Invalid("receipt integrity"));
                    }
                }
            }
        }
        Ok((bytes, record))
    }

    async fn save(&self, before: Option<Vec<u8>>, record: Record) -> Result<(), Error> {
        let clear = encoded(&record)?;
        let limit = if self.protection.is_some() {
            crate::workshop_seal::MAX_SEALED_CLEAR
        } else {
            MAX_RECORD
        };
        if clear.len() > limit || record.projected_size()? > limit {
            return Err(Error::Invalid("record retention bound"));
        }
        let protection_epoch = self
            .protection
            .as_ref()
            .map(|p| p.epoch().ok_or(Error::Unauthorized))
            .transpose()?;
        let value = match &self.protection {
            Some(protection) => protection.seal(&self.protection_context()?, &clear)?,
            None => clear,
        };
        if value.len() > MAX_RECORD {
            return Err(Error::Invalid("record retention bound"));
        }
        let key = self.key.clone();
        let protection = self.protection.clone();
        let committed = Arc::new(AtomicBool::new(false));
        let flag = committed.clone();
        self.backend
            .transact(Box::new(move |reader| {
                if protection
                    .as_ref()
                    .is_some_and(|p| p.epoch() != protection_epoch)
                {
                    return vec![];
                }
                // Read errors refuse the comparison. They never select an absent
                // record or fall back to a nontransactional write.
                if reader.get(&key).ok().as_ref() != Some(&before) {
                    return vec![];
                }
                flag.store(true, Ordering::Release);
                vec![WriteOp::Put { key, value }]
            }))
            .await
            .map_err(|e| Error::Store(e.to_string()))?;
        if self
            .protection
            .as_ref()
            .is_some_and(|p| p.epoch() != protection_epoch)
        {
            // The write may be durable: callers must retain uncertainty and
            // reconcile under fresh custody, never retry as an absent effect.
            return Err(Error::Unauthorized);
        }
        if committed.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(Error::Conflict)
        }
    }

    pub async fn install(&self, subject: [u8; 32]) -> Result<(), Error> {
        if !owner_valid(&self.owner) {
            return Err(Error::Invalid("owner"));
        }
        self.save(
            None,
            Record {
                schema: RECORD_SCHEMA,
                owner: self.owner.clone(),
                binding: Binding {
                    id: self.id,
                    subject,
                    revision: definition(),
                    generation: 1,
                    lifecycle: Lifecycle::Active,
                },
                dissolved: false,
                runs: vec![],
            },
        )
        .await
    }

    /// Begin a model-free run under [`LIMITS`].
    pub async fn begin(
        &self,
        id: u64,
        inputs: Vec<Passage>,
        authority: &impl AuthorityProvider,
        now: u64,
    ) -> Result<(), Error> {
        self.begin_under(id, inputs, authority, now, LIMITS).await
    }

    /// Begin a run whose proposing step is a decision driver's turn capped at
    /// `max_tokens`, under [`model_limits`] (decision-driver D15). Each of its
    /// proposing intents reserves exactly that cap.
    ///
    /// # Errors
    /// As [`Self::begin`], and `Invalid` for a zero or overflowing cap.
    pub async fn begin_model(
        &self,
        id: u64,
        inputs: Vec<Passage>,
        authority: &impl AuthorityProvider,
        now: u64,
        max_tokens: u64,
    ) -> Result<(), Error> {
        let limits = model_limits(max_tokens).ok_or(Error::Invalid("token cap"))?;
        self.begin_under(id, inputs, authority, now, limits).await
    }

    async fn begin_under(
        &self,
        id: u64,
        inputs: Vec<Passage>,
        authority: &impl AuthorityProvider,
        now: u64,
        limits: Limits,
    ) -> Result<(), Error> {
        self.validate_inputs(&inputs)?;
        // Check the prospective artifact before installing an actionable run;
        // an unrenderable selection must not poison its persisted record.
        proposal(self.id, id, &inputs)?;
        let (before, mut record) = self.load().await?;
        if record.dissolved {
            return Err(Error::Inactive);
        }
        if record.runs.len() == MAX_RUNS {
            return Err(Error::Invalid("run retention bound"));
        }
        for run in &record.runs {
            if run.id == id {
                return Err(Error::Invalid("run ID reuse"));
            }
            if !matches!(run.replay(&self.owner)?.phase(), RunPhase::Terminal(_)) {
                return Err(Error::ActiveRun(run.id));
            }
        }
        servitor::admit(
            &record.binding.servitor(),
            servitor::Trigger::Manual,
            authority,
            &requirements(&self.owner, self.id, &inputs),
        )
        .map_err(|_| Error::Unauthorized)?;
        record.runs.push(Run {
            id,
            admitted: record.binding.clone(),
            started: now,
            limits,
            inputs,
            entries: vec![],
            candidate: None,
            proposal: None,
            review: Review::Generating,
        });
        self.save(Some(before), record).await
    }

    /// Persist one accepted intent before the owner can dispatch its bytes.
    /// Source availability/custody still belongs to the owner's action gate.
    ///
    /// A model run's proposing intent reserves its cap against the run's token
    /// limit (decision-driver D12). Servitor refuses an intent the run cannot
    /// afford, and the run then ends with its budget exhausted.
    pub async fn dispatch(
        &self,
        id: u64,
        authority: &impl AuthorityProvider,
        now: u64,
    ) -> Result<Dispatch, Error> {
        let (before, mut record) = self.load().await?;
        let binding = record.binding.servitor();
        if record.dissolved {
            return Err(Error::Inactive);
        }
        let run = record
            .runs
            .iter_mut()
            .find(|r| r.id == id)
            .ok_or(Error::Missing)?;
        let reducer = run.replay(&self.owner)?;
        servitor::revalidate(reducer.ticket(), &binding, authority, &[])
            .map_err(|_| Error::Unauthorized)?;
        let RunPhase::Ready { correlation: c } = reducer.phase() else {
            return Err(Error::Stale);
        };
        if c.step > 2 {
            return Err(Error::Invalid("workflow step"));
        }
        // The reducer checks every other limit at intent; the deadline is
        // checked here so that a step never starts at the deadline itself.
        let intent = Entry::Intent {
            correlation: wire(c),
            at: now,
            reserved: turn::reservation(turn::cap(&run.limits)?, c.step),
        };
        let expired = now.checked_sub(run.started).ok_or(Error::Stale)? >= run.limits.elapsed_ms;
        let refused = if expired {
            true
        } else {
            match run.push(&self.owner, intent) {
                Ok(()) => false,
                Err(Error::Run(servitor::RunError::BudgetExceeded)) => {
                    run.entries.pop();
                    true
                },
                Err(error) => return Err(error),
            }
        };
        if refused {
            run.push(&self.owner, Entry::Budget(now))?;
            self.save(Some(before), record).await?;
            return Err(Error::Budget);
        }
        let dispatch = Dispatch {
            correlation: wire(c),
            installation: self.id,
            protected: self.protection.is_some(),
            issued_at_ms: now,
            deadline_at_ms: run
                .started
                .checked_add(run.limits.elapsed_ms)
                .ok_or(Error::Invalid("run deadline overflow"))?,
            inputs: run.inputs.clone(),
            candidate: run.candidate.clone(),
        };
        self.save(Some(before), record).await?;
        Ok(dispatch)
    }

    /// Revalidate after worker awaits, then atomically persist the proposal and
    /// Completed event. Wrong-generation, duplicate and delayed observations
    /// cannot change a terminal run or a rejected proposal.
    pub async fn observe(
        &self,
        observation: Observation,
        authority: &impl AuthorityProvider,
        now: u64,
    ) -> Result<(), Error> {
        self.observe_guarded(observation, authority, &|| now, &|_| true)
            .await
    }

    /// Recheck the exact stored source selection and sample time after loading
    /// the run. The owner serializes policy changes with the subsequent write.
    pub async fn observe_guarded(
        &self,
        observation: Observation,
        authority: &impl AuthorityProvider,
        clock: &impl Fn() -> u64,
        source_gate: &impl Fn(&Passage) -> bool,
    ) -> Result<(), Error> {
        let (before, mut record) = self.load().await?;
        let binding = record.binding.servitor();
        if record.dissolved {
            return Err(Error::Inactive);
        }
        let c = observation.correlation;
        let run = record
            .runs
            .iter_mut()
            .find(|r| r.id == c.run)
            .ok_or(Error::Missing)?;
        if !run.inputs.iter().all(source_gate) {
            return Err(Error::Unauthorized);
        }
        let now = clock();
        let reducer = run.replay(&self.owner)?;
        servitor::revalidate(reducer.ticket(), &binding, authority, &[])
            .map_err(|_| Error::Unauthorized)?;
        let RunPhase::Awaiting {
            correlation: expected,
            ..
        } = reducer.phase()
        else {
            return Err(Error::Stale);
        };
        if correlation(c) != expected {
            return Err(Error::Stale);
        }
        if now.checked_sub(run.started).ok_or(Error::Stale)? >= run.limits.elapsed_ms {
            run.push(
                &self.owner,
                Entry::Result {
                    correlation: c,
                    at: now,
                    completed: false,
                    model: None,
                },
            )?;
            if !matches!(run.replay(&self.owner)?.phase(), RunPhase::Terminal(_)) {
                run.push(&self.owner, Entry::Budget(now))?;
            }
            run.candidate = None;
            self.save(Some(before), record).await?;
            return Err(Error::Budget);
        }
        let model = match observation.turn {
            Some(turn::Outcome::Failed(reason)) => {
                // A failed or refused turn is journalled, never a brief (D13).
                if c.step != 1 || observation.proposal.is_some() {
                    return Err(Error::Invalid("worker proposal"));
                }
                run.push(
                    &self.owner,
                    Entry::Failed {
                        correlation: c,
                        at: now,
                        reason,
                    },
                )?;
                return self.save(Some(before), record).await;
            },
            Some(turn::Outcome::Decided(model)) => Some(model),
            None => None,
        };
        let drawn = |p: &Proposal| drawn_from(p, self.id, run.id, &run.inputs);
        let accepted = match (c.step, observation.proposal.as_ref()) {
            (0, None) => true,
            (1, Some(p)) => drawn(p),
            // The confirmed brief is the candidate recorded at step 1.
            (2, Some(p)) => run.candidate.as_ref() == Some(p) && drawn(p),
            _ => false,
        };
        if !accepted {
            return Err(Error::Invalid("worker proposal"));
        }
        let wanted = observation.proposal;
        if c.step == 1 {
            run.candidate = wanted;
        } else if c.step == 2 {
            run.proposal = wanted;
            run.review = Review::AwaitingReview;
        }
        run.push(
            &self.owner,
            Entry::Result {
                correlation: c,
                at: now,
                completed: c.step == 2,
                model,
            },
        )?;
        self.save(Some(before), record).await
    }

    /// Close an expired generation, including an intent whose worker produced
    /// no observation. The journal's deadline governs recovery too.
    #[cfg(all(feature = "workshop-worker", not(target_arch = "wasm32")))]
    pub(crate) async fn expire(&self, id: u64, now: u64) -> Result<bool, Error> {
        let (before, mut record) = self.load().await?;
        let run = record
            .runs
            .iter_mut()
            .find(|run| run.id == id)
            .ok_or(Error::Missing)?;
        if now.saturating_sub(run.started) < run.limits.elapsed_ms {
            return Ok(false);
        }
        let phase = run.replay(&self.owner)?.phase();
        if matches!(phase, RunPhase::Terminal(_)) {
            return Ok(matches!(
                phase,
                RunPhase::Terminal(servitor::TerminalOutcome::BudgetExhausted)
            ));
        }
        if matches!(phase, RunPhase::Awaiting { .. }) {
            run.push(&self.owner, Entry::Interrupted(now))?;
        }
        if !matches!(run.replay(&self.owner)?.phase(), RunPhase::Terminal(_)) {
            run.push(&self.owner, Entry::Budget(now))?;
        }
        run.candidate = None;
        self.save(Some(before), record).await?;
        Ok(true)
    }

    /// Explicit recovery records lost read-only work; it never executes it.
    /// A resumed run is still constrained by the original decision/time budget.
    pub async fn interrupt(&self, id: u64, now: u64) -> Result<(), Error> {
        let (before, mut record) = self.load().await?;
        record
            .runs
            .iter_mut()
            .find(|r| r.id == id)
            .ok_or(Error::Missing)?
            .push(&self.owner, Entry::Interrupted(now))?;
        self.save(Some(before), record).await
    }

    /// Pause/revoke/dissolve are owner lifecycle decisions, persisted before
    /// cancelling/joining the separate worker. They never roll back a brief.
    pub async fn lifecycle(
        &self,
        control: Control,
        authority: &impl AuthorityProvider,
        now: u64,
    ) -> Result<(), Error> {
        let (before, mut record) = self.load().await?;
        if record.dissolved {
            return Err(Error::Inactive);
        }
        if record.binding.lifecycle == Lifecycle::Revoked {
            if control != Control::Dissolve {
                return Err(Error::Inactive);
            }
            record.dissolved = true;
            return self.save(Some(before), record).await;
        }
        for run in &mut record.runs {
            let mut phase = run.replay(&self.owner)?.phase();
            if matches!(phase, RunPhase::Terminal(_)) {
                continue;
            }
            match control {
                Control::Pause => {
                    if matches!(phase, RunPhase::Awaiting { .. }) {
                        run.push(&self.owner, Entry::Interrupted(now))?;
                        phase = run.replay(&self.owner)?.phase();
                    }
                    if matches!(phase, RunPhase::Ready { .. }) {
                        run.push(&self.owner, Entry::Paused(now))?;
                    }
                },
                Control::Resume => {
                    let mut active = record.binding.clone();
                    active.lifecycle = Lifecycle::Active;
                    servitor::revalidate(
                        run.replay(&self.owner)?.ticket(),
                        &active.servitor(),
                        authority,
                        &[],
                    )
                    .map_err(|_| Error::Unauthorized)?;
                    run.push(&self.owner, Entry::Resumed(now))?;
                },
                Control::Revoke | Control::Dissolve => {
                    run.push(&self.owner, Entry::Cancelled(now))?
                },
                _ => return Err(Error::Invalid("lifecycle control")),
            }
        }
        record.binding.lifecycle = match control {
            Control::Pause => Lifecycle::Paused,
            Control::Resume => Lifecycle::Active,
            Control::Revoke | Control::Dissolve => Lifecycle::Revoked,
            _ => return Err(Error::Invalid("lifecycle control")),
        };
        if matches!(control, Control::Revoke | Control::Dissolve) {
            record.binding.generation = record
                .binding
                .generation
                .checked_add(1)
                .ok_or(Error::Invalid("generation overflow"))?;
        }
        record.dissolved = control == Control::Dissolve;
        self.save(Some(before), record).await
    }

    pub async fn reject(&self, id: u64) -> Result<(), Error> {
        let (before, mut record) = self.load().await?;
        let run = record
            .runs
            .iter_mut()
            .find(|r| r.id == id)
            .ok_or(Error::Missing)?;
        if run.review != Review::AwaitingReview {
            return Err(Error::Review);
        }
        run.review = Review::Rejected;
        self.save(Some(before), record).await
    }

    /// Assign one operation/destination. A concurrent duplicate may report
    /// Conflict; reloading/repeating returns the winner's identical assignment.
    /// This method performs no destination effect.
    pub async fn accept(
        &self,
        id: u64,
        destination: Destination,
        human: [u8; 32],
        authority: &impl AuthorityProvider,
        now: u64,
    ) -> Result<Acceptance, Error> {
        let (before, mut record) = self.load().await?;
        if record.dissolved || record.binding.lifecycle != Lifecycle::Active {
            return Err(Error::Inactive);
        }
        if destination.owner != self.owner
            || destination.graph.is_empty()
            || destination.revision.is_empty()
            || encoded(&destination)?.len() > 4096
        {
            return Err(Error::Invalid("destination"));
        }
        if !authority.covers(
            servitor::Subject(human),
            &destination_cap(&destination),
            Mode::Write,
        ) {
            return Err(Error::Unauthorized);
        }
        let run = record
            .runs
            .iter_mut()
            .find(|r| r.id == id)
            .ok_or(Error::Missing)?;
        let proposal = run.proposal.as_ref().ok_or(Error::Review)?;
        match &run.review {
            Review::Applying(old)
            | Review::Reconciling(old)
            | Review::Added {
                acceptance: old, ..
            } => {
                if old.destination != destination || old.human != human {
                    return Err(Error::Review);
                }
                return Ok(old.clone());
            },
            Review::AwaitingReview => {},
            _ => return Err(Error::Review),
        }
        if now < run.replay(&self.owner)?.last_at_ms() {
            return Err(Error::Stale);
        }
        let acceptance = Acceptance {
            operation: digest(&(
                "alembic-acceptance-v1",
                &self.owner,
                self.id,
                id,
                proposal.digest,
            )),
            proposal: proposal.digest,
            destination,
            human,
            installation: self.id,
            run: id,
            proposing_subject: run.admitted.subject,
            requested_at_ms: now,
            deadline_at_ms: now
                .checked_add(DEADLINE)
                .ok_or(Error::Invalid("acceptance deadline overflow"))?,
        };
        run.review = Review::Applying(acceptance.clone());
        self.save(Some(before), record).await?;
        Ok(acceptance)
    }

    /// An uncertain target write stays uncertain until that owner's ledger is
    /// queried. A new operation ID or a regenerated note is never allocated.
    pub async fn uncertain(&self, id: u64) -> Result<(), Error> {
        let (before, mut record) = self.load().await?;
        let run = record
            .runs
            .iter_mut()
            .find(|r| r.id == id)
            .ok_or(Error::Missing)?;
        let acceptance = match &run.review {
            Review::Applying(a) | Review::Reconciling(a) => a.clone(),
            _ => return Err(Error::Review),
        };
        run.review = Review::Reconciling(acceptance);
        self.save(Some(before), record).await
    }

    /// Call only after the authenticated destination reports its durable
    /// ledger receipt. Acceptance never appends to the terminal run reducer.
    pub async fn acknowledge(&self, id: u64, receipt: Receipt) -> Result<(), Error> {
        let (before, mut record) = self.load().await?;
        let run = record
            .runs
            .iter_mut()
            .find(|r| r.id == id)
            .ok_or(Error::Missing)?;
        let acceptance = match &run.review {
            Review::Applying(a) | Review::Reconciling(a) | Review::Added { acceptance: a, .. } => {
                a.clone()
            },
            _ => return Err(Error::Review),
        };
        if receipt.operation != acceptance.operation
            || receipt.proposal != acceptance.proposal
            || receipt.destination != acceptance.destination
            || receipt.resource.is_empty()
            || receipt.storage_witness.is_empty()
            || encoded(&receipt)?.len() > 4096
        {
            return Err(Error::Invalid("destination receipt"));
        }
        if let Review::Added { receipt: old, .. } = &run.review {
            return if *old == receipt {
                Ok(())
            } else {
                Err(Error::Invalid("receipt changed"))
            };
        }
        run.review = Review::Added {
            acceptance,
            receipt,
        };
        self.save(Some(before), record).await
    }

    pub async fn view(&self, id: Option<u64>) -> Result<WorkshopView, Error> {
        let (_, record) = self.load().await?;
        let run = match id {
            Some(id) => Some(
                record
                    .runs
                    .iter()
                    .find(|r| r.id == id)
                    .ok_or(Error::Missing)?,
            ),
            None => record.runs.last(),
        };
        let mut controls = vec![];
        if !record.dissolved && record.binding.lifecycle == Lifecycle::Revoked {
            controls.push(Control::Dissolve);
        }
        if !record.dissolved && record.binding.lifecycle != Lifecycle::Revoked {
            controls.extend([Control::Revoke, Control::Dissolve]);
            controls.push(if record.binding.lifecycle == Lifecycle::Paused {
                Control::Resume
            } else {
                Control::Pause
            });
        }
        let mut view = WorkshopView {
            installation: self.id,
            run: run.map(|r| r.id),
            generation: record.binding.generation,
            lifecycle: if record.dissolved {
                InstallationStatus::Dissolved
            } else {
                match record.binding.lifecycle {
                    Lifecycle::Active => InstallationStatus::Active,
                    Lifecycle::Paused => InstallationStatus::Paused,
                    Lifecycle::Revoked => InstallationStatus::Revoked,
                }
            },
            phase: RunStatus::Installed,
            review: run.map(|r| r.review.clone()),
            proposal: run.and_then(|r| r.proposal.clone()),
            usage: Usage::default(),
            limits: run.map(|r| r.limits),
            turns: run.map(turn::turns).unwrap_or_default(),
            controls,
        };
        let active = record.binding.lifecycle == Lifecycle::Active && !record.dissolved;
        if let Some(run) = run {
            let reducer = run.replay(&self.owner)?;
            view.phase = match reducer.phase() {
                RunPhase::Ready { correlation } => RunStatus::Ready(wire(correlation)),
                RunPhase::Awaiting { correlation, .. } => RunStatus::Awaiting(wire(correlation)),
                RunPhase::Paused { correlation } => RunStatus::Paused(wire(correlation)),
                RunPhase::Reconciling { correlation, .. } => {
                    RunStatus::Reconciling(wire(correlation))
                },
                RunPhase::Terminal(outcome) => match outcome {
                    servitor::TerminalOutcome::Completed => RunStatus::Completed,
                    servitor::TerminalOutcome::Refused => RunStatus::Refused,
                    servitor::TerminalOutcome::Cancelled => RunStatus::Cancelled,
                    servitor::TerminalOutcome::Failed => RunStatus::Failed,
                    servitor::TerminalOutcome::BudgetExhausted => RunStatus::BudgetExhausted,
                },
            };
            let usage = reducer.usage();
            view.usage = Usage {
                decisions: usage.decisions,
                tool_calls: usage.tool_calls,
                tokens: usage.tokens,
                elapsed_ms: reducer.last_at_ms() - run.started,
                consecutive_failures: usage.consecutive_failures,
            };
            if active && matches!(run.review, Review::AwaitingReview) {
                view.controls.extend([Control::Accept, Control::Reject]);
            }
            if matches!(run.review, Review::Applying(_) | Review::Reconciling(_)) {
                view.controls.push(Control::Reconcile);
            }
        }
        if active
            && !record.runs.iter().any(|r| {
                r.replay(&self.owner)
                    .is_ok_and(|s| !matches!(s.phase(), RunPhase::Terminal(_)))
            })
        {
            view.controls.push(Control::Run);
        }
        Ok(view)
    }
}

#[derive(Clone, Debug)]
pub struct Dispatch {
    pub correlation: Correlation,
    installation: [u8; 16],
    protected: bool,
    issued_at_ms: u64,
    deadline_at_ms: u64,
    inputs: Vec<Passage>,
    candidate: Option<Proposal>,
}
impl Dispatch {
    /// Fixed original run deadline; persistence waits do not extend it.
    pub fn deadline_at_ms(&self) -> u64 {
        self.deadline_at_ms
    }
    pub fn issued_at_ms(&self) -> u64 {
        self.issued_at_ms
    }
}

#[derive(Clone, Debug)]
pub struct Observation {
    pub correlation: Correlation,
    pub proposal: Option<Proposal>,
    /// The decision driver's part in this result, if one ran. Only this
    /// crate's proposing path sets it.
    turn: Option<turn::Outcome>,
}

/// The same deterministic worker body for every host. It sees captured public
/// bytes and correlation, with no authority provider, store or destination.
pub fn evaluate(dispatch: Dispatch) -> Result<Observation, Error> {
    let c = dispatch.correlation;
    let owner = &dispatch
        .inputs
        .first()
        .ok_or(Error::Invalid("selection"))?
        .source
        .owner;
    if dispatch.protected {
        validate_shape(owner, &dispatch.inputs)?;
    } else {
        validate(owner, &dispatch.inputs)?;
    }
    let proposed = match c.step {
        0 => None,
        1 => Some(proposal(dispatch.installation, c.run, &dispatch.inputs)?),
        2 => match &dispatch.candidate {
            Some(candidate)
                if drawn_from(candidate, dispatch.installation, c.run, &dispatch.inputs) =>
            {
                Some(candidate.clone())
            },
            _ => return Err(Error::Invalid("candidate")),
        },
        _ => return Err(Error::Invalid("workflow step")),
    };
    Ok(Observation {
        correlation: c,
        proposal: proposed,
        turn: None,
    })
}

#[cfg(all(feature = "workshop-worker", not(target_arch = "wasm32")))]
pub mod worker {
    //! Execution transport only. The owner persists lifecycle changes, requests
    //! cancellation, and observes `join`; none of those proves an external effect.
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, AtomicU8},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    };
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    struct Deadline {
        at: Instant,
        disarm: Sender<()>,
        alarm: JoinHandle<()>,
    }

    struct Work {
        dispatch: Dispatch,
        deadline: Option<Instant>,
    }

    const EXITED: u8 = 1;
    const WAKE_ON_EXIT: u8 = 2;

    struct NotifyExit {
        completion: Arc<AtomicU8>,
        wake: armillary::Wake,
    }

    impl Drop for NotifyExit {
        fn drop(&mut self) {
            let previous = self.completion.fetch_or(EXITED, Ordering::AcqRel);
            if previous & WAKE_ON_EXIT != 0 {
                (self.wake)();
            }
        }
    }

    pub struct Worker {
        actor: armillary::ActorHandle<Option<Work>>,
        cancelled: Arc<AtomicBool>,
        completion: Arc<AtomicU8>,
        deadline: Option<Deadline>,
        pub observations: Receiver<Result<Observation, Error>>,
    }
    impl Worker {
        pub fn spawn(wake: armillary::Wake) -> Self {
            Self::spawn_with(wake, None)
        }

        /// With a decider, the proposing step is its turn (decision-driver
        /// D11); every other step, and every step without one, is `evaluate`.
        /// Cancellation reaches an in-flight turn at its next token boundary.
        pub fn spawn_with(wake: armillary::Wake, decider: Option<Decider>) -> Self {
            let cancelled = Arc::new(AtomicBool::new(false));
            let stop = cancelled.clone();
            let completion = Arc::new(AtomicU8::new(0));
            let notify_exit = NotifyExit {
                completion: completion.clone(),
                wake: wake.clone(),
            };
            let (actor, observations) =
                armillary::spawn_named("alembic-evidence-brief", wake, move |commands, updates| {
                    let _notify_exit = notify_exit;
                    while let Ok(Some(Work { dispatch, deadline })) = commands.recv() {
                        let cancelled = || {
                            stop.load(Ordering::Acquire)
                                || deadline.is_some_and(|at| Instant::now() >= at)
                        };
                        if cancelled() {
                            break;
                        }
                        let result = turn::work(dispatch, decider.as_ref(), &cancelled);
                        if cancelled() {
                            break;
                        }
                        updates.emit(result);
                    }
                });
            Self {
                actor,
                cancelled,
                completion,
                deadline: None,
                observations,
            }
        }
        pub fn dispatch(&self, dispatch: Dispatch) -> bool {
            let deadline = self.deadline.as_ref().map(|d| d.at);
            !self.cancelled.load(Ordering::Acquire)
                && self.actor.command(Some(Work { dispatch, deadline }))
        }
        pub fn cancel(&self) {
            self.cancelled.store(true, Ordering::Release);
            let _ = self.actor.command(None);
        }
        pub(crate) fn exited(&self) -> bool {
            self.completion.load(Ordering::Acquire) & EXITED != 0
        }
        /// Register a nonblocking owner wait. After registering, the owner
        /// checks `exited` in case the worker was already done.
        pub(crate) fn wake_on_exit(&self) {
            self.completion.fetch_or(WAKE_ON_EXIT, Ordering::AcqRel);
        }
        /// Arm once for the run, independently of host event-loop polling.
        pub(crate) fn arm_deadline(
            &mut self,
            remaining: Duration,
            wake: armillary::Wake,
        ) -> Result<(), Error> {
            if self.deadline.is_none() {
                let at = Instant::now() + remaining;
                let (disarm, wait) = mpsc::channel();
                let stop = self.cancelled.clone();
                let alarm = thread::Builder::new()
                    .name("alembic-run-deadline".into())
                    .spawn(move || {
                        if wait.recv_timeout(at.saturating_duration_since(Instant::now()))
                            == Err(RecvTimeoutError::Timeout)
                        {
                            stop.store(true, Ordering::Release);
                            wake();
                        }
                    })
                    .map_err(|_| Error::Invalid("worker deadline alarm"))?;
                self.deadline = Some(Deadline { at, disarm, alarm });
            }
            Ok(())
        }
        pub(crate) fn deadline_elapsed(&self) -> bool {
            self.deadline.as_ref().is_some_and(|d| Instant::now() >= d.at)
        }
        pub fn join(mut self) -> Result<(), armillary::ActorError> {
            if let Some(deadline) = self.deadline.take() {
                drop(deadline.disarm);
                let _ = deadline.alarm.join();
            }
            self.actor.join()
        }
    }
}

mod propose;
pub use propose::{ProposeError, Proposed, context, operations, propose_until, propose_with};
mod turn;
pub use turn::Decider;

#[cfg(test)]
mod tests;
#[cfg(all(test, feature = "workshop-worker", not(target_arch = "wasm32")))]
mod driver_tests;

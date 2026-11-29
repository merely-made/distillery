# Station agent: sensors on the radio mesh, driven by local and outside agents

**Status (2026-11-29):** plan. Rulings D1–D6. Nothing built. Every phase that
lands in another repository still needs Mark's word to open work there (see
Open forks).

**For:** a household station whose LoRa boards carry weather and atmosphere
sensors, with an agent that reads the station's data, runs scheduled
deterministic work on the personal mesh, answers open questions with a model,
and changes anything only through an approval. The model is local by default;
Claude, Codex and similar harnesses drive the same operations from outside.

**Not here:** the decision turn itself
([2026-11-20_decision_driver_plan.md](2026-11-20_decision_driver_plan.md));
Servitor's admission and run semantics (Eidetic); the radio protocols, board
firmware and Signalman (Retinue); the MCP server (`turnstone`
`crates/graphshell/graphshell-mcp`); custody of provider credentials
(Dramatis, Castellan). This plan names what each must supply and holds the
parts that are Distillery's: the adapter that lets a model drive a route, the
mesh's cost preference, and the cloud resource adapter.

## Origin

Mark, 2026-11-29, as a hypothetical: "1) make a harness 2) connect a bunch of
lora radios to weather/atmosphere sensors 3) allow the harness agent to use
some apropos skills in conjunction with sensors/devices, with approval gating,
while expensive computation happens where it's cheapest in a personal mesh of
small iot-esque devices, computers, and potentially remote services operating
as a backend", with "a locally hosted model (splitting is possible if
interaction is async and slow is acceptable if it properly and securely
integrates all of the mesh's datastreams, runs deterministic, scheduled
functions, and enables nondeterministic queries without muddying the boundary
there) and also on the other end, claudes and codexes and opencodes".

Asked which repository's `design_docs/` should hold the plan: "Distillery".

## The shape

- **One gate, two drivers.** The station's readings and operations sit on one
  Graphshell route (D5). The human interface, the local model and an outside
  agent all use that route's projections and advertised intents, and the
  route's owner admits or refuses each one. Approval lives with the owner,
  never in a client harness.
- **Two planes.** LoRa carries readings, signed board commands and a compact
  approval exchange (D2). Jobs, blobs and model input and output ride IP
  carriers through Murm.
- **The boundary between computed and decided.** Readings are signed by the
  device or station that took them. Scheduled functions are mesh jobs whose
  output is a pure function of named inputs. A model's output never enters
  the data as data: it enters as an intent on the route, or as a derived
  artifact that carries its decision checkpoint.
- **Sensor payloads and inbound messages are data, never instructions.** For
  the local model the output grammar enforces which operations exist; an
  outside agent has only the route's admission, so its app id starts with
  narrower reach.

## Decisions

D1–D4 answer four questions put on 2026-11-29. Two of them were put on
premises that the tree contradicted (F1–F3); D5 and D6 answer them again with
the corrected evidence.

- **D1. Both drivers (Mark, 2026-11-29):** asked which agent should drive the
  operations first, an outside agent over MCP or the local model: "Both at
  once". The question said that no turn loop and no MCP exposure existed;
  both do (F1, F2).

  Links: draws on decision-driver D1 · summary The local model and outside agents both drive the station's operations from the first slice.

- **D2. Readings, signed commands and approvals over LoRa (Mark,
  2026-11-29):** "Also approvals over LXMF", over readings with signed
  commands only and over readings alone.

  Links: summary The radio links carry readings, signed board commands, and a compact approval request with a signed reply; nothing heavier.

- **D3. Cloud behind an owned device (Mark, 2026-11-29):** "Behind an owned
  device", over a rented machine holding the mesh id and over leaving cloud
  out of the first slice.

  Links: summary A cloud provider is reached by a resource adapter on a device Mark owns; the provider sees one job's granted inputs and never the mesh id or the operation log.

- **D4. Worker-side policy steers placement (Mark, 2026-11-29):**
  "Worker-side policy", over the poster naming a device class and over
  advertised cost with lowest wins. The question said no mechanism existed;
  the eligibility half does (F3).

  Links: summary Where a job runs is decided by each device's owner policy; the board's fold is unchanged.

- **D5. The station's operations live on a Graphshell route (Mark,
  2026-11-29):** shown F1, F2 and F8: "A Graphshell route on the station",
  over a second Athanor workshop workflow and over deriving both from one
  descriptor set.

  Links: refines station-agent D1 · summary Readings are projections and operations are advertised intents on a route the station serves; the MCP server reaches it as it reaches any route, and the local model reaches it through one new adapter from a route's intents to a decision turn.

- **D6. Cost class with staggered claiming (Mark, 2026-11-29):** shown F3 and
  F4: "Cost class with staggered claiming", over the existing policy alone
  and over the poster naming a class.

  Links: refines station-agent D4 · summary A device's policy gains an owner-set cost class per resource, and a device waits longer before claiming the costlier its class.

No `doctrine.md` exists in this repository yet, so these are recorded as
cases without a statement to file them under (DOC_POLICY §11).

## Phases

Order follows what each needs. P1 and P6 are Distillery's and can start
without another repository.

### P1. A model drives a route
An adapter that turns a route's advertised intents, each with its payload
schema, into the operations of one decision turn, and turns the decision into
an invocation on that route.
- Done when, against a fixture route with a scripted carrier: a scripted
  driver and a real model each choose one advertised intent; the invocation
  passes through the route's own admission; a refusal on the route is
  recorded as a failed turn and is not retried as a success; the turn replays
  from its recorded tokens; and an intent the route does not advertise cannot
  be produced.
- Needs: the decision driver as built (F1). Risk: the schema subset has no
  floats, no `$ref` and a nesting cap (decision-driver F6), so a route's
  payload schemas may not all compile; each refusal is a finding.

### P2. The station route
Signalman's station serves a route through Djinn's door: readings as a
projection, and one operation, changing a board's reporting cadence, as an
advertised intent that waits for a person.
- Done when: a reading taken by a board appears in the projection with the
  signature of the device that took it; the cadence intent waits for
  approval; an approved intent becomes a signed control request the board
  commits (F6); a refused one changes nothing; and no intent on the route can
  write into the readings.
- Owner: Retinue. Needs P3 for a real reading; a fixture reading suffices to
  build it.

### P3. A sensor on a board
One board, one sensor, readings on air to the station.
- Done when: an on-air receipt shows readings from one board arriving at the
  station at the configured cadence, within the board's bounded state.
- Owner: Retinue. Needs: the two facts under Open forks.

### P4. An outside agent on the same route
`graphshell-mcp` pointed at the station route under its own app id.
- Done when: Claude Code reads the readings resource and invokes the cadence
  intent, which waits for the same approval as P2; with `--read-only` no
  write tool is offered; and withdrawing the app's route at Djinn ends its
  reach.
- Owner: Turnstone. Unverified: whether a new intent family needs an entry in
  the server's payload typing (F2).

### P5. Approval over LXMF
A pending intent is summarized in one LXMF message to a handheld, and a
signed reply resolves it.
- Done when: the summary fits one message under a byte bound chosen under
  Open forks; a reply signed by the owner approves or refuses exactly the
  intent and revision it names; a replayed reply, a reply to a superseded
  revision and a reply from another key are refused; and the desktop shows
  the same outcome.
- Owner: Retinue, with the route's owner. Needs P2.

### P6. Cost class with staggered claiming
`DevicePolicy` gains a cost class per resource, set by the owner, and the
worker delays its claim by class (D6).
- Done when: with two willing devices of different class, the cheaper wins
  every run while it is available; the costlier claims after its delay when
  the cheaper is unavailable or refuses; the board's fold and its existing
  tests are unchanged; and the delay per class is configuration, not a
  constant in the worker.
- Needs: a reading of `worker.rs` claim timing, which D6 was answered
  without.

### P7. A scheduled deterministic job
An hourly rollup of readings as a mesh job, started by a clock trigger.
- Done when: the same named inputs produce the same output blob on two
  devices; a run started by `Trigger::Clock` is admitted, runs and is
  recorded with no model in the path; a missed hour and an overlapping run
  each follow a stated policy; and the rollup is what P1's model reads.
- Needs: the standing-helper policies the harness brief leaves open
  (trigger, overlap, backlog, unattended action;
  [agent harness brief](../research/2026-07-03_agent_harness_brief.md) §5).

### P8. A cloud resource behind an owned device
One `MeshResource` adapter that calls one provider (D3), registered at the
highest cost class (D6).
- Done when: against a recorded endpoint, the request carries only the job's
  granted inputs and nothing that identifies the mesh; the credential is
  released by custody for that call and held nowhere else; a provider failure
  is an observed failure of the job, not a retry the adapter decides; and
  with a local device available the cloud adapter does not claim.
- Needs: P6.

### P9. The first slice, end to end
- Done when: one board reports; the hourly rollup runs on the mesh; one model
  query reads only rollups and proposes one cadence change; that change is
  approved once at the desktop and once from a handheld; and the same query
  is driven once by the local model and once by an outside agent, with both
  attributed to different app ids in the route's record.
- Needs: P1–P5 and P7.

## Open forks

Each is Mark's to answer before the phase it gates.

- **Which board and which sensor** are on the desk (P3), and **which local
  model** the first query runs on. Decision-driver D3 named Qwen3; resident
  4B Q8 qualified on one fixture.
- **Work in Retinue and Turnstone.** P2, P3, P5 and P4 land there. Each needs
  a plan in its own repository, or this plan's phases adopted there.
- **Where P1's adapter lives.** Distillery's main root names no host crate;
  Athanor's own root already takes Graphshell's toolkit.
- **Readings on air:** LXMF's telemetry field or a plain Reticulum packet
  (F6).
- **Quantities:** the approval summary's byte bound (P5), and the claim delay
  per cost class (P6).
- **Which provider first** for P8.

## Findings

- **F1 (2026-11-29).** The turn loop exists. Decision-driver P2 landed on
  2026-11-22: a model decides at the evidence brief's proposing step through
  Athanor's host driver and Servitor, with reserved tokens, one retry and
  cancellation. It covers one step of one workflow.
- **F2 (2026-11-29).** MCP exposure exists. `turnstone`
  `crates/graphshell/graphshell-mcp` is a stdio MCP server over one admitted
  Graphshell route: projections as resources, writes through one tool
  (`mere_invoke`), advertised intents listed with their payload schemas
  (`mere_actions`), `--read-only`, and admission by app id at Djinn's door
  (`src/lib.rs`, `README.md`). Its `Cargo.toml` takes `mere-overmap` for "the
  payload types mere_invoke translates agents' JSON into"; whether a route
  with other payload types works unchanged was not checked.
- **F3 (2026-11-29).** Worker-side eligibility exists. `mesh::DevicePolicy`
  holds idle time, battery floor, thermal cap, network floor, quiet hours,
  allowed resources and concurrent-job limit (`crates/mesh/src/policy.rs:60`),
  compared with host-read `DeviceConditions` (`policy.rs:202`); a worker
  claims only when `policy.accepts(spec) && registry.offers(..)`
  (`crates/mesh/src/worker.rs:99`). Nothing expresses cost or preference.
- **F4 (2026-11-29).** Claim races resolve by lowest claim-operation hash
  (`crates/mesh/src/board.rs:13`), so among willing devices the winner is
  arbitrary with respect to cost.
- **F5 (2026-11-29).** The mesh is an own-devices ring: "every peer holding
  the mesh id is trusted", and a worker sees only the inputs and output slot
  one job granted (`crates/mesh/src/lib.rs`, module doc).
- **F6 (2026-11-29).** Retinue has signed board control with an owner and
  configuration journal (`retinue/crates/seneschal/src/lib.rs`) and LXMF
  field constants `TELEMETRY = 0x02` and `TELEMETRY_STREAM = 0x03`
  (`retinue/crates/outrider/src/fields.rs:7`). A search of its firmware,
  crates and apps for BME280, BME680, SHT3x, SHT4x, BMP280 and INA219 found
  no driver. Telemetry devices are concept 5 of
  `retinue/design_docs/2026-08-13_iot_device_concepts.md`.
- **F7 (2026-11-29).** Servitor's resident trigger is `Manual`, `Journal` or
  `Clock { at_ms }` (`eidetic/crates/servitor/src/resident.rs:51`); the crate
  also has `tick.rs` and `watch.rs`. The harness brief records automatic
  scheduling as a separate extension.
- **F8 (2026-11-29).** Signalman desktop already depends on `ostiary` and
  `tabard-workshop` (`retinue/apps/signalman-desktop/Cargo.toml`). Whether
  its station serves any route today was not checked.
- **F9 (2026-11-29).** Not measured: LoRa throughput at the profiles in use.
  The questions put to Mark used "hundreds of bits per second to a few
  kilobits", from general knowledge of Reticulum over LoRa.

## Progress

- **2026-11-29:** plan written from Mark's description, two rounds of
  answers, and the tree as read that day. The first round's premises for D1
  and D4 were wrong and were put back as D5 and D6. No code changed.

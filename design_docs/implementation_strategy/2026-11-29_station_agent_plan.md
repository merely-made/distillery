# Station agent: sensors on the radio mesh, driven by local and outside agents

**Status (2026-12-23):** in progress. Rulings D1–D18. P1 is done (F14 to
F16). P2 is started in Retinue under its own plan (D15); nothing else is
built. The shared MCP server has its own plan in Graphshell; P4 here is only
the outside-agent test.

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

  Links: amends station-agent D1 · summary Readings are projections and operations are advertised intents on a route the station serves; the MCP server reaches it as it reaches any route, and the local model reaches it through one new adapter from a route's intents to a decision turn.

- **D6. Cost class with staggered claiming (Mark, 2026-11-29):** shown F3 and
  F4: "Cost class with staggered claiming", over the existing policy alone
  and over the poster naming a class.

  Links: amends station-agent D4 · summary A device's policy gains an owner-set cost class per resource, and a device waits longer before claiming the costlier its class.

- **D7. The first readings are the radio's own (Mark, 2026-11-30):** told
  "No sensors on hand, still have my heltec v4s and one t114" and shown F10:
  "Radio readings the boards already make", over buying a weather sensor
  first and over fixture readings only.

  Links: summary The first slice reads noise floor, RSSI, channel load and airtime from each board; a weather sensor is a later reading kind on the same path.

D8–D10 answer three questions put on 2026-11-30 after the route contract was
read for P1 (F11, F12).

- **D8. The adapter's home (Mark, 2026-11-30):** asked whether P1's adapter
  lives in Athanor, in Distillery, or split with its pure parts in
  Graphshell's chirograph: "I thought athanor was intended for dataset
  generation… like session memory to long term mem? I always thought of it
  as eidetic-related for that reason, like servitor. Oh well! 3 and 1 seem
  reasonable". Answered with F13 and put back as D11.

  Links: draws on decision-driver D5, decision-driver D10 · summary Athanor or the split are both acceptable homes; Distillery's own crate is not chosen.

- **D9. A model is offered only actions with a form (Mark, 2026-11-30):**
  shown F11: "Only actions with a form", over also offering form-less
  actions with no payload.

  Links: amends station-agent D5 · summary The operations of a route turn are exactly the advertised actions that carry an input form; an action without one is invisible to the model.

- **D10. The caller sets declining per turn (Mark, 2026-11-30):** "Caller
  sets it per turn", over always offering a `none` operation and over never
  offering one.

  Links: summary Each route turn says whether the model may decline; nothing is assumed.

- **D11. Chirograph first, then Athanor (Mark, 2026-11-30):** shown that
  Athanor takes chirograph by `branch = "main"`: "Chirograph first, then
  Athanor", over all in Athanor with the pure parts lifted later and over
  all in Athanor for good.

  Links: amends station-agent D8 · summary Form-to-schema and decision-to-payload are functions in Graphshell's chirograph; the turn is a module in Athanor behind a `route` feature; nothing reaches Graphshell's main without Mark's word.

D12–D15 answer four questions put on 2026-11-30 when P2 was started and
Retinue was read for it (F17–F20).

- **D12. The station signs readings for now (Mark, 2026-11-30):** shown F19:
  "Station signs now, board later", over boards signing on the device and
  over unsigned readings for P2.

  Links: summary The station signs each reading it records with its station key and names the attached board it came from; signing on the board is later firmware work.

- **D13. The first operation is the station's collection cadence (Mark,
  2026-11-30):** shown F20: "Station collection cadence", over a reporting
  interval added to board configuration and over an operation boards
  already commit.

  Links: summary The approved intent changes how often the station samples and records a board; a signed board command waits for a board setting worth changing.

- **D14. The station route is its own Retinue crate (Mark, 2026-11-30):**
  shown F17: "New Retinue crate", over a module in `signalman-desktop` and
  over the `signalman` library.

  Links: summary The endpoint (projection, form-bearing intent, pending approvals) is a crate testable alone against a fixture; Signalman's desktop mounts it beside its station actor.

- **D15. Retinue keeps a plan for its phases (Mark, 2026-11-30):** "A
  Retinue plan", over tracking Retinue's code from this plan.

  Links: summary Retinue's station route plan adopts P2, P3 and P5; this plan keeps P1, P6, P7, P8 and P9 and points there.

- **D16. The MCP server reads the published choices (Mark, 2026-12-23):**
  asked whether each station action is hand-coded in `graphshell-mcp` or the
  server reads the choices the station already publishes: "read". For an
  action that carries an input form, the server composes the payload from the
  form. Actions without a form keep the typed table of
  `mere:engine-split D232`, since a form holds only exact choices (F11).

  Links: draws on station-agent D9, station-agent D11 · amends mere:engine-split D232 · summary The MCP server composes a form-bearing action's payload from the form the route publishes; actions without a form keep their typed translation.

- **D17. Outside agents may use the station, on the Reticulum terms (Mark,
  2026-12-23):** asked whether agents can use the station at all, given that
  `mere:capability-door D27` closes Retinue's routes to them: "i think it's
  fine as long as the source of things under the reticulum license is not
  used for AI training or violence". This opens the station's route. The
  question was about the station, so other Retinue routes stay closed. An
  agent harness still links no Retinue crate. The licence's own terms are
  wider than this wording (F21) and bind wherever they are.

  Links: amends mere:capability-door D27 · summary An outside agent may use the station's route; Reticulum-licensed source is not used for AI training or violence, and Retinue's other routes stay closed to agents.

- **D18. Reticulum is not used to build datasets (Mark, 2026-12-23):** asked
  whether station readings can ever be training data: "I think that we should
  not use reticulum to build datasets." Sensor data meant for a dataset is
  opt-in and travels over another transport: "other protocols (meshcore?) are
  possible for that role of communicating sensor data anyway, making it opt in
  entirely". MeshCore is his example, not a choice made. The yardstick: "Our
  use of reticulum should be in line with meshchatx or columba", two
  messengers built on it.

  On distribution, his view, not a legal finding: "are we distributing an
  implementation of the reference code to use for the prohibited conditions?
  I would say no, we're not rebasing burn onto reticulum." He notes that much
  depends on how Mark Qvist reads his own licence, and that he "could let us
  license a subimplementation". That is a possibility, not a plan.

  Links: draws on station-agent D17 · summary Nothing carried over Reticulum goes into a dataset; sensor data meant for one is opt-in and uses another transport.

No `doctrine.md` exists in this repository yet, so these are recorded as
cases without a statement to file them under (DOC_POLICY §11).

## Phases

Order follows what each needs. P1 and P6 are Distillery's and can start
without another repository.

### P1. A model drives a route
An adapter that turns a route's advertised actions into the operations of one
decision turn, and turns the decision into an invocation on that route. The
operations are the actions that carry an input form (D9), each form read as a
closed JSON Schema of the endpoint's exact choices; the turn says whether the
model may decline (D10).
- First slice (D11), in Graphshell's chirograph: `ActionFormV1::values_schema`
  and `ActionFormV1::compose_payload_json`. Done when every value the schema
  admits composes to the payload the string form composes, values outside it
  are refused by name, and chirograph stays wasm-clean. Done (F14).
- Second slice, in Athanor behind a `route` feature. Done when, against a
  fixture route with a scripted carrier: a scripted driver and a real model
  each choose one advertised action; the invocation passes through the
  route's own admission; a refusal on the route is recorded as a failed turn
  and is not retried as a success; a stale reply is reported with the
  revision now current; the turn replays from its recorded tokens; an action
  the route does not advertise, or one without a form, cannot be produced;
  and a turn that may not decline offers no `none`.
  Built as `athanor::route` (F15). Recording the turn is the caller's: the
  module returns the decision and an `Outcome`, and keeps no journal.
  Done (F15, F16).
- Needs: the decision driver as built (F1), and the first slice on
  Graphshell's pushed main.

### P2. The station route
Signalman's station serves a route through Djinn's door: readings as a
projection, and one operation, changing how often the station samples and
records a board (D13), as an advertised intent that waits for a person.
Readings are signed by the station (D12) and the operation is a station
setting (D13).
- Owner: Retinue, in its own crate (D14). Its done-conditions live in
  Retinue's `design_docs/2026-11-30_station_route_plan.md`, SR1–SR3 (D15).

### P3. Readings from the boards
The Heltec V4s and the T114 report the radio readings they already make (D7).
- Owner: Retinue; its done-conditions are the station route plan's SR4.

### P4. An outside agent on the same route
`graphshell-mcp` pointed at the station route under its own app id.
- Done when: Claude Code reads the readings resource and invokes the cadence
  intent, which waits for the same approval as P2; with `--read-only` no
  write tool is offered; and withdrawing the app's route at Djinn ends its
  reach.
- The account the agent runs under has model training switched off (D17,
  F21).
- Needs: the station route served by a live Djinn (Retinue's plan, SR3), and
  S2 (published choices, D16) and S4 (agent marks) of Graphshell's shared MCP
  server plan
  (`graphshell/design_docs/graphshell_docs/implementation_strategy/2026-12-23_shared_mcp_server_plan.md`),
  which holds the server's own work.

### P5. Approval over LXMF
A pending intent is summarized in one LXMF message to a handheld, and a
signed reply resolves it.
- Owner: Retinue; its done-conditions are the station route plan's SR5.
  Needs P2.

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

- **Which local model** the first query runs on. Decision-driver D3 named
  Qwen3; resident 4B Q8 qualified on one fixture.
- **Which weather sensor** to buy, when one is wanted (P3, later).
- **Athanor's README** still describes the furnace that moved to Pandect
  (F13).
- **The claim delay per cost class** (P6).
- Retinue's forks (readings on air, the approval byte bound, how the owner
  approves, cadence choices, which key signs) moved to its station route
  plan.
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
- **F10 (2026-11-30).** Hardware on hand (Mark): Heltec V4 boards and one
  T114; no sensors. The boards already make readings: `radio-hand` records
  bounded radio observations, at most 64 bytes each, with boot id, sequence
  and uptime (`retinue/crates/radio-hand/src/observation.rs`), and the host
  parses RNode reports for current RSSI, noise floor, airtime, channel load
  and battery (`retinue/crates/tulle/src/rnode/stats.rs`). Neither firmware
  reads a temperature or battery ADC; the V4 holds `ADC1` as an entropy
  source (`retinue/firmware/heltec-v4-phy/src/main.rs:151`). Not checked:
  whether observations or reports cross the air today or only serial.
- **F11 (2026-11-30).** An advertised action's `payload_schema` is a schema
  name, a string such as `knot.block.run/v1`, not a JSON Schema
  (`graphshell/crates/chirograph/src/lib.rs`, `AdvertisedAction`). What
  describes a payload is the optional `input_form`: `ActionFormV1`, named
  fields each with exact endpoint-supplied choices
  (`graphshell/crates/chirograph/src/titulus.rs:277`), composed into
  canonical CBOR by `compose_payload`
  (`graphshell/crates/chirograph/src/titulus/forms.rs`). Forms have no free
  text and no numbers. D5 was answered on a description that said routes
  advertise payload schemas a model could be held to; D9 narrows it.
- **F12 (2026-11-30).** Settles F2's open item. `graphshell-mcp` types an
  agent's JSON into canonical CBOR per known intent and refuses any other:
  "this server does not know the payload of ..."
  (`turnstone/crates/graphshell/graphshell-mcp/src/payloads.rs`, `encode`).
  It does not use input forms.
- **F13 (2026-11-30).** Athanor began as the distillation daemon for
  short-term to long-term memory
  ([alembic memory and engrams](../technical_architecture/2026-06-09_alembic_memory_and_engrams.md)).
  Its furnace passes moved to `pandect::furnace` on 2026-10-31
  (`crates/athanor/src/lib.rs`, module doc), and its code is now the Alembic
  workshop's authority half and the decision-turn trait. Its README still
  describes the furnace as the default feature.
- **F14 (2026-11-30).** P1's first slice: `ActionFormV1::values_schema`,
  `ActionFormV1::compose_payload_json` and the error `ValuesNotAnObject` in
  `graphshell/crates/chirograph/src/titulus/forms.rs`, with three tests.
  `cargo test -p chirograph` passes (99 and 5), and
  `cargo check -p chirograph --target wasm32-unknown-unknown` passes. The two
  new functions carry the same clippy warning as the two beside them.
- **F15 (2026-11-30).** P1's second slice: `athanor::route` behind the
  `route` feature (`crates/athanor/src/route.rs`): `offered`, `operations`,
  `describe`, `choose` and `turn`. Eight scripted tests pass
  (`crates/athanor/src/route/tests.rs`): only valid forms naming their own
  schema are offered; nothing unoffered, no form-less action, no value
  outside the choices and no undeclared decline reaches the carrier; the
  payload equals the form's own composition at the snapshot's epoch and
  revision; refusals and stale replies are outcomes, a lost session an
  error. Choices made in building it, open to Mark: an intent advertised
  twice on one instance is not offered; an endpoint's `Rejected` reply and a
  carrier refusal are one `Outcome::Refused`; a form with no fields takes no
  `values`; the offered actions are described in words after the caller's
  context, since the schema carries only values. The operations use only
  `const`, `enum` with `null`, `anyOf` and closed objects, and esp compiles
  them (F16).
- **F16 (2026-11-30).** The real-model condition, on the RTX 4060 with the
  pinned Qwen3-0.6B in `models/qwen3-0.6b`
  (`a_model_chooses_an_offered_action_and_its_decision_replays`, ignored
  without `ESP_QWEN3_DIR`), built against chirograph at Graphshell
  `20841f9c`. Told the owner wants board 0 to report less often: with
  declining not offered it decided
  `{"instance":0,"intent":"station.cadence.set","values":{"every":"300s"}}`
  in 22 tokens, accepted by the fixture route with the form's own payload;
  with declining offered it decided `{"decline":true}` in 6 tokens, twice.
  The declinable decision repeated under greedy decoding and replayed from
  its checkpoint. One prompt is not a measure of the model's judgement; that
  it declined a stated wish when allowed is worth watching in P9. All nine
  route tests pass. Getting there needed two fixes outside this plan's
  code: Graphshell's bans hook refused every commit after a fresh resolve
  took `windows-sys 0.101.0` through `dirs-sys 0.5.0`, answered with two
  stopgap skips (Graphshell `5de10a4e`); and a fresh resolve took
  `cubecl-macros 0.12.0-pre.3` against the `cubecl-ir 0.12.0-pre.2` Burn
  holds, so the IR no longer compiled, answered by patch rows holding the
  two macro crates at CubeCL's `v0.12.0-pre.2` tag in both of this
  repository's roots, to be removed when Burn takes pre.3. Graphshell's host
  lock shows the same CubeCL skew; nothing there failed, and it is not
  patched.
- **F17 (2026-11-30).** Retinue serves no Graphshell route. Signalman's
  desktop owns the station actor, a `station_custody::SitedStation` polling
  Postilion management snapshots (`retinue/apps/signalman-desktop/src/station.rs`),
  and already takes `sceno`, `tabard`, `tabard-workshop` and `ostiary`
  (its `Cargo.toml`). Knot serves its route through `graphshell-door`'s
  `projection-provider` feature
  (`graphshell/host/crates/graphshell/graphshell-door/src/projection_provider.rs`),
  as does `mere-resident`.
- **F18 (2026-11-30).** A route has no pending result: `IntentResult` is
  `Accepted`, `Rejected` or `Stale` (`graphshell/crates/chirograph/src/lib.rs:467`),
  and `Accepted` is documented as "Validation/dispatch acceptance is pending,
  never terminal completion" (`chirograph/src/command_invocation.rs:70`). An
  intent that waits for a person is accepted, its request shown in a
  projection until the owner resolves it.
- **F19 (2026-11-30).** Nothing signs a board's reading. A radio
  observation's checksum "does not authenticate a board or carrier"
  (`retinue/crates/radio-hand/src/observation.rs:10`), and Signalman's
  collection bundle treats collector identity and carrier labels as
  unauthenticated (`retinue/apps/signalman/src/observation.rs`).
- **F20 (2026-11-30).** Boards have no reporting cadence. The V4 firmware
  records observations on radio events (`radio_owner.rs`, `listening_started`
  and its neighbours) and replies over USB best-effort
  (`retinue/firmware/heltec-v4-phy/src/host.rs:154`); Seneschal's operations
  are `Capabilities` through `AdapterPolicy` and its public configuration
  holds carriers and transport policy, no interval
  (`retinue/crates/seneschal/src/control/model.rs:90`,
  `public_configuration.rs`). F6's "signed board control" exists, but no
  board setting is a cadence.

- **F21 (2026-12-23).** The Reticulum License, read at RNS and LXMF `master`,
  has two conditions beyond keeping its notice. The software "shall not be
  used in any kind of system which includes amongst its functions the ability
  to purposefully do harm to human beings", and "shall not be used, directly
  or indirectly, in the creation of an artificial intelligence, machine
  learning or language model training dataset, including but not limited to
  any use that contributes to the training or development of such a model or
  algorithm". D17's wording is about source; both conditions are about use of
  the software, and the first turns on what a system can do. So a dataset
  built from data the software carried may be covered; that reading is not
  legal advice, and D18 keeps clear of the question.
  Neither condition mentions an agent operating the software or reading its
  source. Retinue's adoption note (`retinue/design_docs/2026-10-05_reticulum_license_adoption.md`)
  already limits reading upstream source to accounts with model training off.
  In the stack the licence covers four crates: `retinue`, `outrider`, `tulle`
  and `radio-hand`. Signalman desktop, `station-custody`, `postilion` and the
  board firmware link them, as do Murm's and Graphshell's optional Reticulum
  backends. `station-route` and `graphshell-mcp` do not depend on them, and
  the route hands an agent readings, not source. A board running this
  firmware links them whatever it transmits over, so a dataset's sensor path
  needs checking on the board as well as on the air.

## Progress

- **2026-11-29:** plan written from Mark's description, two rounds of
  answers, and the tree as read that day. The first round's premises for D1
  and D4 were wrong and were put back as D5 and D6. No code changed.
- **2026-11-30:** hardware on hand recorded (F10) and D7 answered; P3
  restated around the boards' own radio readings. No code changed.
- **2026-11-30:** the route contract read for P1; D8–D11 answered; P1 split
  into a chirograph slice and an Athanor slice. The chirograph slice is
  written and tested in its own worktree (F14), stopped before commit.
- **2026-11-30:** on Mark's word the chirograph slice was committed to
  Graphshell's main and pushed (`20841f9c`). The Athanor slice is built and
  the real model chose on the fixture route (F15, F16). P1 is done.
- **2026-11-30:** P2 started on Mark's word. Retinue read (F17–F20); D12–D15
  answered; P2 restated around a station-signed reading and the station's
  collection cadence, and handed to a Retinue plan. No code changed.
- **2026-12-23:** D16 recorded; the fork on how P4 reaches form-bearing
  actions is closed. No code changed.
- **2026-12-23:** D17 recorded with the licence check (F21). The MCP server's
  work moved to Graphshell's shared MCP server plan; P4 keeps the test. No code
  changed.
- **2026-12-23:** D18 recorded; the fork on station readings and training is
  closed. No code changed.

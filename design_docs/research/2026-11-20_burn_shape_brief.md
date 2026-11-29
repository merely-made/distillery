# Burn shape: how esp, Distillery and the workshop sit on Burn

**Date:** 2026-11-20
**Status:** direction brief, endorsed by Mark the same day (D1). Nothing here
is built; the two plans it feeds carry the work.

**Extends** the [Burn utilization brief](2026-07-04_burn_utilization_brief.md),
whose commitment 2 ("Burn stays behind the seams") this brief keeps and makes
concrete for a second decoder architecture, outside weight formats and an
agent. **Feeds** the
[decision-driver plan](../implementation_strategy/2026-11-20_decision_driver_plan.md)
and the [Inkling body plan](../implementation_strategy/2026-11-20_inkling_body_plan.md).

## Decisions

- **D1. The shape (Mark, 2026-11-20):** asked "What do you think is the best
  way to shape esp, distillery, alembic, etc. to use burn?", given the five
  statements below, and asked whether to write them up: "Yes".

  Links: draws on mere:house-style D12 · plans decision-driver, inkling-body · summary Only esp touches Burn; bodies split from generation services; one executed weight layout with importers; Distillery places work and splits by stages; no custom Burn kernels.

D2 to D4 answer three questions put on 2026-11-29 before the body trait of
statement 2 was written. The evidence given: generation reaches the llama
body through three calls and three facts.

- **D2. Rewind is in the trait (Mark, 2026-11-29):** "Include rewind now
  (Recommended)", over a trait that only steps. The saving for the
  workshop's turns was stated as unmeasured.

  Links: refines D1 · summary A body rewinds its state to an earlier position, starting over by default; the llama body rewinds anywhere unless staged.

- **D3. Embedded input is reserved (Mark, 2026-11-29):** "Reserve it now
  (Recommended)", over token ids only.

  Links: refines D1 · plans inkling-body · summary A body reads input vectors, with token ids as the embedded case, so image frames need no second trait change.

- **D4. The provider is generic over its body (Mark, 2026-11-29):** "Generic
  with llama as default (Recommended)", over one provider holding a boxed
  body.

  Links: refines D1 · summary `DecoderProvider<M: Body = DecoderModel>`; choosing between bodies at run time stays at `InferenceProvider`.

## The five statements

1. **Only esp touches Burn.** Outside esp, Burn is named in one file,
   `crates/distillery/src/remote.rs`, the lease-bound Burn Remote resource.
   Athanor and Alembic see neither Burn nor esp; they see a decision-driver
   trait (decision-driver D5).

2. **Inside esp, a body is separate from the generation services.** A body is
   one architecture: its config, its forward pass, its cache, the tensors it
   reads. The services are sampling, the output grammar, checkpoints,
   streaming and the provider. Today sampling, the grammar and streaming do
   not name the llama body at all; `generate`, `provider`, `stage`,
   `checkpoint`, `lora` and `train` name its types 54 times between them
   (F1). A body trait goes in before the Inkling body is written, so a second
   architecture does not copy the provider. Built 2026-11-29 (D2 to D4, F8):
   `generate` and `provider` are generic over `Body`; `stage`, `checkpoint`,
   `lora` and `train` are the llama body's own and still name it.

3. **One weight layout is executed; outside formats are imported.** What
   runs is Burn's quantized tensor scheme (inkling-body F6). NVFP4, MXFP8 and
   GGUF are readers at the edge (inkling-body D9). The same rule holds for
   every other seam: Hugging Face inputs, JSON Schema for operations
   (decision-driver D7), the model's chat template where one is selected
   (decision-driver D8). Standards at the edges, own formats inside only
   where replay, durability or Burn's kernels require them.

4. **Distillery decides where and when, never how.** It owns the GPU gate
   (`gpu.rs`), the leases and layer-stage work across the mesh
   (`inference_stage.rs`, esp's `StageExecutor`). A model is split across
   devices by stages, which hand work over at layer boundaries. Burn Remote
   is for running a whole model on another machine, since it carries every
   tensor operation over the network.

5. **Stay close to Burn's releases; write no custom kernels.** The tree is on
   0.23.0-pre.2 with exact pins and a patched `burn-remote`, and each Burn
   move has been costly. A weight format Burn cannot execute is decoded at
   the edge rather than given a kernel of ours. For Inkling's NVFP4 experts
   this means decoding each expert to half floats as it streams, which is the
   proposed answer to inkling-body fork 1; it is unmeasured.

## What Burn buys and costs

Buys: one codebase for browser, desktop and mesh, and training in the same
stack. Costs: each new architecture is ported by hand, and quantization
trails llama.cpp. Speed against llama.cpp is unmeasured here. The cost is why
statement 2 matters: a body has to be cheap to add.

The browser half of "buys" held on the cohort the tree is on only after a
fork: CubeCL 0.12.0-pre.2 does not compile for wasm (F3), and nobody saw it
for eight days. Statement 5 has a price when the tree sits on a prerelease,
and a browser build belongs among the checks run at every Burn move.

## Outside reference: lorasmith

`RegaLabs/lorasmith` (MIT OR Apache-2.0; first commit 2026-11-09, one author,
44 commits, version 0.1.1; read 2026-11-20) fine-tunes Llama, Mistral, Qwen2
and Qwen3 models with LoRA and QLoRA on Burn 0.23.0-pre.2, the cohort esp is
on. It is a training and export tool with no inference provider, no
mixture-of-experts and no GGUF reader. What it shows that bears on this
repository:

- **The 4-bit layout.** Its QLoRA uses the scheme esp uses: `QuantValue::Q4S`
  in blocks of 32 with an f32 scale. Its source states the reason for 32 by
  measurement (one scale per projection takes Qwen2.5-0.5B's loss from 5.1 to
  19.9; blocks of 32 keep it at 5.1) and calls it "the layout of GGUF's
  Q4_0". If that holds, GGUF's Q4_0 and Q8_0 import into Burn's scheme
  nearly exactly, and the K-quant files do not. Not checked against the GGUF
  specification here.
- **Two Burn changes it depends on.** A factored LoRA forward
  (tracel-ai/burn#6465) and a quantized matmul that autodiff keeps packed
  (tracel-ai/burn#6503); it pins a personal fork of Burn carrying both.
  Whether esp's autodiff trainer over a 4-bit base needs either is unchecked.
- **Chat templates through minijinja**, with `minijinja-contrib`'s Python
  compatibility, rendering a model's own template as transformers does. The
  renderer decision-driver D8 names.
- **A GGUF writer** (Q8_0, vocabulary and pretokenizer tables, SentencePiece),
  the mirror of the reader inkling-body P1g needs.
- **Parity by tiny fixtures**: small checkpoints per family with expected
  outputs generated by the reference implementation.

It is a reference to read, not a dependency: it is a binary, it overlaps esp,
and it is eleven days old. Whether any of its code is taken, with
attribution, is Mark's to rule.

## Findings

- **F1 (2026-11-20).** References to the llama body's types
  (`DecoderModel`, `DecoderLayer`, `DecoderConfig`, `LayerKvCache`,
  `DecoderAttention`) under `crates/esp/src/infer/decoder/`: `stage.rs` 15,
  `provider.rs` 12, `generate.rs` 10, `lora.rs` 7, `train.rs` 7,
  `checkpoint.rs` 3; `constraint.rs`, `streaming.rs` and `sample.rs` 0.
- **F2 (2026-11-20).** `crates/distillery/src/inference.rs:141` and
  `crates/distillery/src/inference_stage/lane.rs:106` label a flex device
  "burn-ndarray". Burn 0.23 has no ndarray backend, so the recorded backend
  name is wrong.

- **F3 (2026-11-20).** `cubecl-runtime` 0.12.0-pre.2 fails to compile for
  `wasm32-unknown-unknown` (`tune/tuner.rs:25` imports a function from a
  module `tune/mod.rs` compiles only off wasm). Carried by the
  `mark-ik/cubecl` fork; with it the browser probe passes headed
  (2026-11-21). Detail is in the models plan's Findings of both dates.
- **F4 (2026-11-28).** The landscape, checked at source on this date
  (GitHub and crates.io directly unless marked):
  - Burn's newest release is still 0.23.0-pre.2 (2026-11-09); stable is
    0.22.1. Burn's source has no GGUF support; `burn-store` reads burnpack,
    safetensors and PyTorch files. Pull requests #6465 (factored LoRA
    forward) and #6503 (packed quantized matmul under autodiff) are open.
  - `tracel-ai/burn-lm`, Tracel's LLM inference engine on Burn, was archived
    on 2026-09-04, and `tracel-ai/models` no longer holds `llama-burn`, which
    esp's decoder documentation names as its reference. No upstream project
    supplies a GGUF reader, new architectures or an LLM runtime on Burn; esp
    carries that itself, which raises the weight of statement 2.
  - CubeCL's `main` has restructured `cubecl-runtime`'s tune module; the file
    the `mark-ik/cubecl` fork patches no longer exists there. Whether `main`
    compiles for wasm is untested.
  - Open Responses (OpenAI, January 2026; given to the Linux Foundation's
    Agentic AI Foundation) is an open specification of the Responses API
    with Ollama, vLLM, LM Studio, Hugging Face and OpenRouter as partners;
    Ollama serves only its stateless form (web sources). Chat Completions
    remains the universally served API; llama.cpp's server documents it.
  - MCP's current specification is `2026-07-28` (spec repository releases);
    per secondary sources it removed the initialize handshake and the session
    header. The Rust SDK `rmcp` is at 3.12.0.
  - Foundations: wgpu 30.0.2, iroh 1.5.0 and minijinja 3.1.0 are the newest
    releases. `tokenizers` is at 0.23.2 stable with 1.0.0-rc.5 published
    2026-11-20. safetensors is at 0.8 across the repository since `30debc5`.
  - Not checked: SentencePiece and tiktoken support, the quantization
    formats in circulation, how close Gemma and Phi are to the llama body,
    A2A beyond secondary sources, and p2panda upstream.
- **F5 (2026-11-28).** What reaching most models needs, in the order
  proposed to Mark: a provider for served models behind `InferenceProvider`
  (Chat Completions first, shaped so Open Responses can sit beside it); our
  own GGUF reader (inkling-body D9) and SentencePiece tokenizers; Gemma and
  Phi variants of the llama body; MCP at the 2026-07-28 revision when the
  agent needs tools outside the stack. Not ruled.
- **F6 (2026-11-28).** A survey of other projects that run or train
  language models on Burn, read through the GitHub API by a research lane.
  Two entries were checked again at source (the first two below: files
  present, dual licence files present); the rest is the lane's reading.
  Projects to learn from, and to credit where we do:
  - `eidola-ai/qwen3-burn` (MIT OR Apache-2.0, Burn 0.20): `src/gguf.rs`, a
    GGUF reader that puts Q4_0 and Q8_0 straight into Burn's packed layout
    and decodes the K-quants; `src/vision.rs`, Qwen3-VL's vision encoder and
    projector.
  - `zspacelabs/bunsen` (Apache-2.0 OR MIT, Burn 0.22.1): the `CachedLm` and
    `StackedLm` traits that let architectures with different forward passes
    share one generation driver, and Gemma 1 to 3 as one config of composable
    blocks. No quantization and no GGUF. This is statement 2's split, already
    designed.
  - `RegaLabs/lorasmith` (Apache-2.0 OR MIT, Burn 0.23.0-pre.2): weights are
    packed on the CPU and then moved, because a GPU that once held full
    weights keeps the memory reserved; a SentencePiece vocabulary reader; a
    GGUF writer. Its QLoRA savings depend on Burn #6465 and #6503, still open.
  - `nicolaslara/burn-lm`, the fork continuing Tracel's archived engine: a
    paged KV cache and a decode kernel with a counted "kernel ran" check. No
    licence file in the fork or upstream, so read-only until confirmed.
  - `inventwithdean/Qwen-3.5` (MIT, Burn 0.22.1): hand-written Q8F CubeCL
    kernels.
  Not to be reused: `AustinC/whisper-in-wasm` and `9prodhi/qwen3-burn-amp`
  (no licence), `sehaxe/burn-msa` (AGPL-3.0).
  What the lane reports of Burn itself, unverified here: `main` has merged a
  fused NVFP4 matmul (#6440) and attention over a key/value cache (#6393),
  neither in 0.23.0-pre.2; pre.2 ships `burn-shard`, a multi-device split;
  GGUF import (#1187) is an open request with no implementation. If #6440
  holds, inkling-body fork 1 may be settled by the next Burn release, and
  statement 5's "decoded at the edge" would not be needed for NVFP4.
  Nothing surveyed streams layers or experts to fit a model larger than
  VRAM. One reported measurement: Burn wgpu at about 26 tokens a second on
  Qwen3-0.6B where MLX reaches 222 (Burn issue #4512, Burn 0.20).
- **F7 (2026-11-28).** F6's report that Burn `main` runs a fused NVFP4
  matmul is true on Metal and partly true here. Measured on the RTX 4060
  through wgpu: 0.23.0-pre.2 executes none of NVFP4, MXFP4 or MXFP8 on the
  GPU and all of them on the CPU; `main` multiplies NVFP4 on the GPU only
  when stored as `PackedU32`, and still reports it unsupported. Detail:
  inkling-body F7. Statement 5's "decoded at the edge" therefore still
  stands for this GPU, and a capability read from source is not one until
  it has run on the hardware in question.

- **F8 (2026-11-29).** The body trait as built
  (`crates/esp/src/infer/decoder/body.rs`). `Body` has a state type, the
  device, three facts (vocabulary size, context window, end ids), `embed`,
  `read_embedded`, `read` as the two combined, and `rewind`. The generation
  loop and `DecoderProvider<M: Body = DecoderModel>` name only the trait.
  What stays on the llama body: layer streaming, the layer cache, stages and
  the shared-matrix layout, with the constructors that read its checkpoint.
  Checked by three tests: a body with no transformer in it runs through the
  generation loop and through the provider's tokenizing, streaming and end
  handling; the llama body rewound from five tokens to two and given two
  more gives the scores of a fresh read of those four (largest difference
  under 1e-5 on the CPU backend). A staged llama body rewinds only to zero,
  since its hosts hold the keys and values. No caller rewinds yet, and the
  saving for a multi-turn session is unmeasured. The shape follows bunsen's
  `CachedLm` and `StackedLm` (zspacelabs/bunsen, Apache-2.0 OR MIT), credited
  in the module header and the esp README; the code is esp's own.

## Progress

- **2026-11-20:** written after Mark's endorsement. No code changed.
- **2026-11-20:** F3 added after the browser probe failed to compile.
- **2026-11-22:** statement 1 holds as built: with `workshop-model`, Athanor
  names Distillery in one file (`crates/athanor/src/decision_model.rs`) and
  names neither esp nor Burn; Distillery knows nothing of Athanor
  (decision-driver D10). Statement 2's body trait is not started.
- **2026-11-28:** F4 and F5 added after checking the landscape at source.
- **2026-11-28:** F6 added: the survey of Burn language-model projects.
- **2026-11-28:** F7 added after running the formats on this machine.
- **2026-11-29:** D2 to D4 recorded; the body trait of statement 2 built (F8).

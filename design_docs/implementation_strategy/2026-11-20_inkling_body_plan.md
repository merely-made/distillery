# Inkling body: Inkling 2 Mini as a second decoder body in esp

**Status (2026-12-02):** plan, with P0 done for the text decoder (F11), P1
done (the config, tokenizer and weights read; F13), P2 done (the text
decoder runs on the CPU and matches the reference on a small model and on
the published checkpoint; F14, F15), and
P1g (the GGUF reader) built for Qwen3 and
compared with esp's own 4-bit and 8-bit conversions on the GPU (F9).

**For:** running `thinkingmachines/Inkling-2-Mini` (Apache-2.0, 26.4B
parameters, released 2026-11-20) in esp on Burn, through the existing
provider seam, so the decision driver
([2026-11-20_decision_driver_plan.md](2026-11-20_decision_driver_plan.md))
can select it.

**Not here:** the agent itself (decision-driver plan); fine-tuning Inkling;
any change to the llama-family body.

## Origin

Mark, 2026-11-20: the goal is the model running in the stack, not only a
harness test against an outside runtime.

## Decisions

- **D1. The model in the stack (Mark, 2026-11-20):** asked whether the goal
  was testing a harness with this model or getting the model running in the
  stack: "The goal is the latter".

  Links: summary Inkling 2 Mini is to run in esp on Burn, not only behind an outside runtime.

- **D2. Weights may be fetched (Mark, 2026-11-20):** "we can download and use
  the model freely".

  Links: summary The Apache-2.0 checkpoint and its quantized derivatives may be downloaded and used.

- **D3. The whole checkpoint (Mark, 2026-11-20):** "Everything in the
  checkpoint", over text only and over text plus vision.

  Links: summary The port covers the text decoder, the vision encoder and projector, and the multi-token-prediction head.

- **D4. The laptop, and the mesh (Mark, 2026-11-20):** asked which machine it
  runs on, with the laptop as option 1 and the mesh as option 3: "1, but also
  3!"

  Links: summary The model must run on the Windows laptop and also split across devices through the mesh host.

D5–D8 answer four recommendations put on 2026-11-20, in one answer: "I accept
your recommendations".

- **D5. Port from transformers (Mark, 2026-11-20):** accepted as recommended:
  the transformers implementation is the source and the exact-weights parity
  reference, run on CPU; llama.cpp is a sanity check only.

  Links: summary The transformers implementation is the port source and parity reference; llama.cpp GGUFs are a sanity check.

- **D6. Read NVFP4 and MXFP8 directly (Mark, 2026-11-20):** accepted as
  recommended, over converting at import into esp's block formats. F6 found
  afterwards bears on this; see open fork 1.

  Links: summary esp reads the checkpoint's own quantization rather than requantizing it at import.

- **D7. Text, laptop GPU, vision, prediction head, mesh (Mark, 2026-11-20):**
  accepted as recommended; the order of the phases below.

  Links: summary The port lands in the order text decoder, laptop GPU, vision, MTP head, mesh split.

- **D8. Stream experts first, mesh second (Mark, 2026-11-20):** accepted as
  recommended: attention, norms and the router on the GPU, experts in RAM.

  Links: summary The 8 GB fit is tried first by streaming experts from RAM, then by a device split.

- **D9. NVFP4/MXFP8 and GGUF readers, both now (Mark, 2026-11-20):** "Both
  now", over building the NVFP4/MXFP8 reader first and measuring a GGUF
  import before deciding. Asked as part of aligning esp with outside
  standards; the GGUF reader serves every family esp runs, not only Inkling.

  Links: summary esp gains import readers for NVFP4/MXFP8 and for GGUF together; Burn's scheme stays the executed layout.

D10 to D12 answer three questions put on 2026-11-29 before the GGUF reader
(P1g) was written.

- **D10. Our own GGUF parser (Mark, 2026-11-29):** "Our own, credited
  (Recommended)", over the `gguf-rs-lib` crate. The evidence given: the
  container is about 300 lines, and the block decoders would be ours either
  way.

  Links: refines D9 · summary esp parses GGUF itself, strictly, with no new dependency; the design is credited to eidola-ai/qwen3-burn.

- **D11. Which tensor types first (Mark, 2026-11-29):** "Floats, Q8_0, Q4_0,
  Q4_K, Q5_K, Q6_K (Recommended)", over floats and Q8_0 only and over every
  type including the IQ family.

  Links: refines D9 · summary The reader decodes F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K and Q6_K and refuses every other type by name.

- **D12. The tokenizer is rebuilt from the GGUF (Mark, 2026-11-29):** "Rebuild
  it from the GGUF (Recommended)", over requiring `tokenizer.json` beside it.

  Links: refines D9 · summary One GGUF file is enough to import a model; a pre-tokenizer name outside the tested table is refused.

D13 and D14 answer two questions put on 2026-12-02, after F9 and F10.

- **D13. Fork 1 moves to the GPU phase (Mark, 2026-12-02):** "Move fork 1
  to P3 (Recommended)", over keeping P1 waiting. The evidence given: the
  reader and the CPU path are the same under every candidate; only GPU
  execution differs.

  Links: summary P1 and P2 no longer wait on fork 1; it is ruled before P3.

- **D14. An 8-bit candidate, ruled after measuring (Mark, 2026-12-02):**
  "Add 8-bit, rule after measuring (Recommended)", over ruling now for
  8-bit, for f16 or for waiting on Burn.

  Links: refines D6 · summary Fork 1 gains esp's Q8Block32 as a candidate and is ruled on error and speed measured on Inkling's own tensors.

D15 to D17 answer three questions put on 2026-12-02, after F11 and F12.

- **D15. Parity in two steps (Mark, 2026-12-02):** "Tiny fixture, then real
  weights offloaded (Recommended)", over the tiny fixture alone and over
  running the reference on another machine. The evidence given: the
  reference decodes every expert to bf16 at load, about 53 GB, and the
  laptop has 32 GB (F12).

  Links: refines D5 · summary esp's Inkling body is matched exactly against a tiny random-weight reference model, then against the real checkpoint run through transformers with weights paged from disk.

- **D16. The reference environment (Mark, 2026-12-02):**
  "Code\testing\distillery\reference-env", over `C:\t\python-envs` and
  over not installing yet. It holds CPU-only torch and transformers 5.25.1.

  Links: summary The Python environment that makes esp's reference fixtures lives at Code/testing/distillery/reference-env, outside every repository.

- **D17. Its own module and feature (Mark, 2026-12-02):** "infer/inkling/,
  own feature (Recommended)", over a submodule of `decoder` and over
  moving both bodies under `infer/bodies/`.

  Links: summary The Inkling body is `esp::infer::inkling` behind a feature `inkling` that depends on `decoder`.

D18 answers fork 1, put on 2026-12-02 with F16's measurements.

- **D18. Experts on the GPU as stored (Mark, 2026-12-02):** "As stored
  (Recommended)", over as stored with half floats kept as a fallback,
  over half floats, and over Q8Block32.

  Links: refines D6 · summary On the GPU the experts are Burn's packed NVFP4 and MXFP8 tensors built from the checkpoint's own codes and scales; no second layout is kept.

D19 and D20 were put on 2026-12-02 with F17's measurements.

- **D19. Ordinary weights cast at use (Mark, 2026-12-02):** "Cast at use
  (Recommended)", over a setting between the two routes and over half
  floats throughout.

  Links: summary On the GPU Inkling's non-expert weights are held as half floats and widened to f32 for each multiply; activations stay f32.

- **D20. Input table on the host, output table on the GPU (Mark,
  2026-12-02):** "Input on host, output on GPU (Recommended)", over a
  setting per table, over both on the GPU and over both on the host.

  Links: summary Inkling's input embedding is looked up in host memory and its output embedding sits on the GPU.

D21 was put on 2026-12-02.

- **D21. The provider's identity hashes the whole weights file, streamed
  (Mark, 2026-12-02):** "Hash the whole file, streamed (Recommended)",
  over a remembered hash beside the file, over the header and config
  only, and over a setting between these.

  Links: summary The Inkling provider's model identity covers every byte of the weights file, read once through a streaming hash at each load.

D22 was put on 2026-12-02 with F19's measurements.

- **D22. Experts written in Burn's bytes, with a host cache (Mark,
  2026-12-02):** "If threading is only possible with 4… we should
  consider that. But 2 makes sense to me", where 2 was "Direct bytes plus
  a host cache" and 4 "Build ahead on other threads". Threading is not
  tied to 4: worker threads can fill the host cache under 2. Whether they
  should is left until 2 is measured.

  Links: summary esp lays an expert's stored codes and scales straight into Burn's packed byte layout, and built experts are also kept in host memory under their own budget setting so a GPU miss the host holds is only an upload.

D23 was put on 2026-12-03 when the checkpoint's chat template would not
parse (F21).

- **D23. The chat template reader passes the generation marker (Mark,
  2026-12-03):** "ChatTemplate reads past it (Recommended)". The other
  options were stripping it in the Inkling loader only, keeping an edited
  template of our own, and patching minijinja.

  Links: summary esp's ChatTemplate, for every model, parses a copy of the source in which the reference library's generation and endgeneration statements become an always-true if, while the session binds the hash of the source as shipped.

D24 to D31 were put on 2026-12-03 with F22's assessment of the vision
path.

- **D24. esp takes raw pixels (Mark, 2026-12-03):** "esp takes raw pixels
  (Recommended)". The other options were a decoder behind an esp feature
  and a separate stack crate that decodes.

  Links: summary esp's image type is a width, a height and 8-bit RGB or RGBA bytes, the caller decodes image files, and esp names no image decoder.

- **D25. Pixels in the request, a hash in the record (Mark, 2026-12-03):**
  "Pixels in the request, hash in the record (Recommended)". The other
  options were storing the pixels in every durable record and naming
  images by hash with the pixels in a caller's store.

  Links: summary a generation request carries its images' pixels, the durable record keeps each image's size and a hash of its pixels, and a resume or replay is refused unless the caller supplies images that match.

- **D26. Where the vision encoder runs is a setting (Mark, 2026-12-03):**
  "A setting; CPU by default here (Recommended)". The other options were
  always the CPU, and the GPU with a smaller expert budget.

  Links: summary InklingSettings chooses whether the vision encoder is off, on the CPU or on the body's device, and the laptop GPU profile runs it on the CPU and moves its output rows to the GPU.

- **D27. An image-size limit that refuses (Mark, 2026-12-03):** "A limit
  setting that refuses (Recommended)". The other options were no limit as
  in the reference, and a limit with an optional resize.

  Links: summary a setting caps the image tokens one image may take, an image over it is refused with the limit named, and esp never resizes an image.

- **D28. The reference's own image processor is run (Mark, 2026-12-03):**
  "Install torchvision in the reference env". The other options were
  copying its arithmetic in the test script, and both.

  Links: summary torchvision is installed into the local reference environment so the parity scripts run the reference's image processor itself.

- **D29. The placeholder id is an optional config field (Mark,
  2026-12-03):** "Optional config field, reference default
  (Recommended)". The other options were a tokenizer lookup by name and a
  constant.

  Links: summary esp's config reader takes the image placeholder id and the vision encoder's position base, activation and layer-scale start as optional fields that default to the reference library's values.

- **D30. The provider repeats the placeholder (Mark, 2026-12-03):** "The
  provider (Recommended)". The other option was the caller.

  Links: summary a prompt carries one image placeholder per image in order, the provider repeats each to its image's token count, and a prompt whose placeholders and images differ in number is refused.

- **D31. The encoder loads on the first image and is kept, by a setting
  (Mark, 2026-12-03):** "A setting: loaded on first image, kept
  (Recommended)". The other options were loading at open and reading per
  image.

  Links: summary the vision encoder's weights are read when the first request with an image arrives and stay loaded, and a setting can load them at open or drop them after each use.

D32 to D35 were put on 2026-12-03 with the survey of the provider's
image path: resume compares the saved request to the supplied one field
for field, distillery's journal refuses a record over 1 MiB, esp names
no hash crate, and five places in the decoder provider read prompt ids.

- **D32. One images field, saved as size and hash (Mark, 2026-12-03):**
  "One field; saved as size and hash (Recommended)". The other options
  were pixels as a separate argument to the generate calls, and two
  request types.

  Links: summary GenerationRequest has one images list, a request written to a record writes each image as its width, height, format and hash and never its pixels, equality compares those four, and a request read from a record cannot run until matching images are supplied.

- **D33. esp hashes images with blake3 (Mark, 2026-12-03):** "esp, with
  blake3 always on (Recommended)". The other options were eidetic's hash
  behind esp's persistence feature, and a hash supplied by the caller.

  Links: summary esp names the blake3 crate directly and hashes an image's width, height, format and pixels when the image is made, in every build.

- **D34. One Body method for a prompt with images (Mark, 2026-12-03):**
  "One new Body method, refusing by default (Recommended)". The other
  options were changing the existing read method, and a hook on the
  provider.

  Links: summary the Body trait gains one method that reads a prompt's ids together with its images, its default refuses any image, and the decoder provider's prompt-reading places call it.

- **D35. A chat message's content is text or parts (Mark, 2026-12-03):**
  "Content is text or a list of parts (Recommended)". The other options
  were content as free JSON, and callers writing the image turn by hand.

  Links: summary a chat message's content is either a string or a list of text and image parts, an image part carries no pixels and only marks the image's place, and the pixels ride in the request in the same order.

D36 and D37 were put on 2026-12-03 when the provider's image path came
back built (F25).

- **D36. Two Body methods for images (Mark, 2026-12-03):** "Keep the two
  (Recommended)", refining D34's one. The other options were one method
  with the body repeating placeholders, and one method plus a second
  trait.

  Links: refines D34; summary the Body trait has two defaulted methods for images, one giving an image's placeholder id and token count and one reading a prompt's ids with its images, and the provider does the repeating.

- **D37. The journal's resume takes images (Mark, 2026-12-03):** "Add it
  now (Recommended)". The other options were leaving a journal resume of
  an image run refused, and a pixel store beside the journal.

  Links: summary distillery's inference lane resumes a journaled run that has images when the caller supplies images matching the recorded sizes and hashes.

- **D38. The prediction head's source and check (Mark, 2026-12-03):** "vLLM
  source, checked by a torch copy (Recommended)", closing fork 3 and
  refining D5 for the head (F27). One lane writes a plain PyTorch CPU
  script from vLLM's code, fed the main model's layer states from the
  transformers reference; a separate lane writes the Rust. The other
  options were that plus llama.cpp's draft tokens, llama.cpp alone, and
  leaving the head unbuilt.

  Links: refines D5; summary the prediction head is ported from vLLM's Inkling 2 drafter at commit eca2dfec and checked against a separate plain PyTorch transcription of the same code.

- **D39. The head's weights are downloaded (Mark, 2026-12-03):** "Yes,
  download it (Recommended)", for `mtp.safetensors` from
  `thinkingmachines/Inkling-2-Mini` into `models/inkling-2-mini`. The other
  option was to build from the loader and config alone.

  Links: summary mtp.safetensors is fetched from the hub repository into the ignored models directory.

- **D40. How drafted tokens are accepted (Mark, 2026-12-03):** "A setting,
  exact match by default (Recommended)". Exact match keeps a drafted token
  only when it equals the main model's own choice, so output and replay
  equal a run without drafting; rejection sampling is the other value, and
  a durable record names the rule. The other options were exact match
  only, and rejection sampling at positive temperature with no setting.

  Links: summary accepting drafted tokens is a setting with exact match and rejection sampling, exact match by default, named in the durable record.

- **D41. Where the drafter lives (Mark, 2026-12-03):** "Same setting as
  vision; off by default (Recommended)": Off, CPU, or the body's device,
  off until P5's measurement shows a gain here. The other options were the
  same setting defaulting to CPU, and to the body's device.

  Links: summary the drafter has the vision tower's placement setting, Off or Cpu or Body, and is off by default.

- **D42. How the loops reach a drafter (Mark, 2026-12-03):** "One
  defaulted draft method; rewind does the dropping (Recommended)". `Body`
  gains `draft`, returning no tokens by default, and the Inkling body gets
  a real `rewind`. The other options were a separate drafter trait and an
  Inkling-only loop.

  Links: summary the Body trait gains one defaulted draft method, and rejected tokens are dropped through rewind, which the Inkling body implements.

- **D43. Which loops draft (Mark, 2026-12-03):** "One shared step, used by
  all of them (Recommended)": the provider's durable loop, the plain loop
  and the async variants. The other options were the provider and plain
  loops, and the provider loop alone.

  Links: summary drafting, checking and accepting is one shared step that every generation loop in esp's decoder calls.

- **D44. The acceptance rule on replay (Mark, 2026-12-03):** "Record
  always; refuse only where tokens could differ (Recommended)", applying
  D40. The record names off, exact or rejection; off and exact replay
  each other; rejection replays only as rejection. The other options were
  refusing any difference, and marking rejection only.

  Links: applies D40; summary a durable record always names the acceptance rule, off and exact match replay each other, and rejection sampling replays only as itself.

- **D45. Rejection sampling and constraints (Mark, 2026-12-03):**
  "Constrained requests use exact match (Recommended)", and the record
  says which rule ran. The other options were refusing the combination
  and constraining the drafter as well.

  Links: summary a constrained request under the rejection setting is checked by exact match, and its record names exact match.

- **D46. Where the acceptance rule is set (Mark, 2026-12-03):** "Provider
  default, request may override (Recommended)". A request that asks to
  draft on a body whose drafter is off is refused. The other options were
  the provider alone and the request alone.

  Links: summary the provider holds the default acceptance rule and a request field may override it for one run.

- **D47. A bad head config (Mark, 2026-12-03):** "Refuse at open, as now
  (Recommended)", keeping P1's rule that a checkpoint is read or refused
  whole. The other option was vLLM's, refusing only when drafting is on.

  Links: summary a malformed mtp_config refuses the checkpoint at open whether or not drafting is on.

- **D48. Seeds for rejection sampling's draws (Mark, 2026-12-03):**
  "Separate streams per step (Recommended)": one each for drafting,
  accepting and redrawing, made from the request seed, a fixed label and
  the position where the step started; the checkpoint stores no extra
  counts. The other options were one stream continuing the sampler, and
  one stream per committed position.

  Links: summary rejection sampling draws from three streams per step, each seeded from the request seed, a label and the step's starting position.

- **D49. A pause inside a rejection step (Mark, 2026-12-03):** "Record the
  step's start; redo on resume (Recommended)". The checkpoint gains the
  position where the step began; a resume rebuilds there, drafts again
  from the same streams and skips tokens already committed. The other
  option was holding the pause to the end of the step.

  Links: summary a checkpoint taken inside a rejection step records where the step began, and a resume redoes the step from there.

- **D50. The journal's marker for rejection (Mark, 2026-12-03):** "A list
  of markers (Recommended)". distillery's required-semantics field becomes
  a list, `images/v1`, `acceptance/rejection-v1` or both; old records with
  one string still read. The other option was combined single values.

  Links: summary distillery's durable record carries a list of required-semantics markers, with one for rejection sampling beside the one for images.

- **D51. How far the Inkling body rewinds (Mark, 2026-12-03):** "Setting,
  default 8 (Recommended)": `rewind_depth`, defaulting to the head's block
  size, about 12.4 MiB a run on the published model. The other options
  were a default of 7, and 0 when drafting is off.

  Links: summary the Inkling body rewinds exactly over a set number of positions, a setting defaulting to the head's block size.

- **D52. Where the Inkling body splits (Mark, 2026-12-04):** "At the
  loop's edges only (Recommended)". Stages are layers 0 to 5, 6 to 17 and
  18 to 23, or unions of neighbours; any other cut is refused (F30). The
  other options were any block boundary, and any layer.

  Links: summary the Inkling body splits only before layer 6 and before layer 18, giving at most three stages.

- **D53. The stage protocol (Mark, 2026-12-04):** "One protocol, v2: a
  named list of tensors (Recommended)", used by both bodies, the llama
  body sending a list of one; v1 is retired. The other options were a
  second protocol for Inkling, and packing everything into one tensor.

  Links: summary the inference stage protocol becomes v2, a versioned list of named f32 tensors used by every body, and v1 is retired.

- **D54. What a split body can do (Mark, 2026-12-04):** "Full body: all
  rows, rewind and drafting (Recommended)". Every stage returns a row per
  position, each stage has a call that drops its last rows, and the draft
  head's states travel back to the drafter. The other options were rows
  and rewind with drafting refused, and the llama stages' last row only.

  Links: summary a split Inkling body returns scores for every row, rewinds within its depth and drafts, as the single-device body does.

- **D55. What counts as two devices (Mark, 2026-12-04):** "Both:
  one-machine test as the gate, two machines for done (Recommended)". The
  other options were the laptop's CPU and GPU, and two machines only.

  Links: summary P6 is guarded by a one-machine two-endpoint test and is done on a run split between the laptop and a second fleet machine.

- **D56. The second machine (Mark, 2026-12-04):** "iMac-M4", over Q-PC
  (recommended) and T-PC. It has 16 GB, 10 cores and 1.2 TB free (F30).

  Links: summary the second device for P6's done run is the Apple Silicon iMac.

- **D57. How the weights get there (Mark, 2026-12-04):** "Through the mesh
  courier". P6 takes on the models plan's M3: the transport courier in the
  host config, the checkpoint delivered as a blob over the mesh,
  receipted. The other options were a copy over SSH (recommended) and a
  hub download on that machine.

  Links: summary the checkpoint reaches the second machine through the mesh courier, which P6 adopts from the models plan's M3.

- **D58. The device on the second machine (Mark, 2026-12-04):** "let's
  review upstream and try 1, best effort", option 1 being the CPU for the
  done run with that machine's GPU tried and recorded. Upstream Burn is
  reviewed first for the packed-tensor path (F16) on Metal.

  Links: summary the done run's remote stage is on the CPU, and after a review of upstream Burn the same stage is tried on that machine's GPU, best effort, with the outcome recorded.

- **D59. What receipted means (Mark, 2026-12-04):** "The leased path's own
  records, plus a result file (Recommended)": each host's lease steps, the
  journaled placements, traffic counts, both token lists, the layer ranges
  per machine and the weight hashes on both, kept under
  `Code/testing/distillery`. The other options were a result file alone
  and a new signed receipt type.

  Links: summary a split run is receipted by its hosts' lease steps, the journaled placements, traffic counts and a result file with both token lists and the weight hashes.

- **D60. The form the weights travel in (Mark, 2026-12-04):** "Inkling as
  a layer-library row; courier moves the pieces (Recommended)", refining
  D57. esp gains an Inkling import into the layer library and an expert
  source that reads from it; the second machine receives only its stage's
  layers (F31). The other options were whole files as large blobs, which
  needs murm's transport changed, and both.

  Links: refines D57; summary the Inkling checkpoint is imported into the layer library as content-addressed pieces, and the courier delivers a stage's pieces.

- **D61. What runs on the second machine (Mark, 2026-12-04):** "A
  distillery binary with a TOML settings file (Recommended)":
  `distillery-host`, with identity, mesh id, data root, bind address,
  devices and budgets from a file a person writes, serving any model's
  stages. The other options were an example program and a test harness
  driven over SSH.

  Links: summary a distillery-host binary configured by a TOML settings file starts a mesh host with a stage service.

- **D62. How hosts find each other (Mark, 2026-12-04):** "A setting: mDNS
  on, plus listed peer addresses (Recommended)". The other options were
  listed addresses only, and tickets.

  Links: summary a host's settings turn local discovery on or off and may list known peers by key and address.

- **D63. The drafter for distillery's rejection resume test (Mark,
  2026-12-04):** "The small Inkling fixture (Recommended)". Distillery's
  test of a rejection-sampling run stopped inside a step and resumed uses
  the small Inkling model with its draft head. The other options were
  burn as a distillery dev-dependency with a scripted model, a public
  scripted drafter in esp behind a feature, and leaving coverage at the
  journal's unit tests.

  Links: refines D49; summary distillery's end-to-end test of a rejection run stopped mid-step and resumed drafts with the small Inkling fixture.

- **D64. Past the draft head's position limit (Mark, 2026-12-04):** "Stop
  drafting, keep generating (Recommended)". Once a block would pass the
  head's `max_position_embeddings`, Inkling's `draft` returns no tokens
  and the run continues undrafted. The other options were to clamp the
  position as vLLM does, and to refuse the request.

  Links: refines D42; summary past the draft head's position limit the body drafts nothing and generation continues.

- **D65. A host's identity source (Mark, 2026-12-04):** "Add the custodian
  source now". `distillery-host` takes its mesh identity from djinn's
  custodian as well as from a seed file on disk; the settings key names
  the source. The other options were a seed file now with the custodian
  later, and a seed file only.

  Links: refines D61; summary the host binary reads its mesh identity from a seed file or from djinn's custodian, chosen in the settings file.

- **D66. A fixed listen port (Mark, 2026-12-04):** "Add a bind-port
  setting in murm (Recommended)". murm's transport gains a port setting
  and the host's settings file a port key, so a listed peer address
  (D62) stays valid across a restart. This widens the work into the murm
  repository. The other options were to rely on mDNS and re-listing, and
  to ledger the gap for murm.

  Links: refines D62; summary murm's transport gains a bind-port setting and the host settings file a port key so listed peer addresses survive restarts.

- **D67. The library row for a body in pieces (Mark, 2026-12-04):** "A
  general named-pieces format (Recommended)": one row format any body
  can use, a list of named pieces with sizes and digests and the body
  kind. Inkling is its first user; llama rows stay as they are. The other
  options were an Inkling-only format and a second version of the expert
  format with named parts.

  Links: refines D60; summary a general named-pieces row format records a body's pieces in the layer library, with Inkling as its first user.

- **D68. What holds the pieces (Mark, 2026-12-04):** "Muniment's
  directory store, measured first (Recommended)", after the redb library
  took 32.1 GB for 20.16 GB of pieces. Its size and import time are
  measured on the published model before the switch; the redb copy is
  then removed. The other options were keeping redb and packing bigger
  pieces to suit it.

  Links: refines D60; summary the piece library moves to muniment's directory store once its size and import time are measured on the published model.

- **D69. Where the drafter runs in a split (Mark, 2026-12-04):** "On the
  coordinator, as built (Recommended)". The coordinator keeps the
  embedding, output head and draft head (about 2.49 GB); the captured
  states come back to it each read, and D41's setting picks its device
  there. The other options were a setting naming any stage holder, and
  the last stage's device.

  Links: refines D54; summary in a split run the output head and the draft head stay on the coordinator.

- **D70. A rewind that fails on a remote stage (Mark, 2026-12-04):**
  "Start over, and record it (Recommended)". The coordinator rebuilds the
  run from the first token and the run's placements record the restart.
  The other options were to fail the request, and a setting.

  Links: refines D54; summary a failed staged rewind restarts the run from the first token and is recorded in the placements.

- **D71. P6 is cut back to the two-device run (Mark, 2026-12-04):** "Cut
  the cruft", after asking whether the effort was necessary or contrived:
  "I'm not trying to create burn. I'm not trying to make claude code or
  cursor." Kept, because they are the two-device run itself: stage
  protocol v2 and the Inkling stages (D52 to D54), the stream-end fix,
  the courier fixes and the host binary with a seed-file identity (D57,
  D59, D61, D62), and the piece import as built. Withdrawn: the custodian
  identity source (D65), the murm bind port (D66), the named-pieces row
  format (D67), the directory store (D68), and a separate idle-window
  setting for stages. The custodian code was removed before commit; the
  murm change is kept only as a patch under `Code/testing/murm/`. The
  draft head (P5) stays as built and off.

  Links: contradicts D65; contradicts D66; contradicts D67; contradicts D68; summary P6 is cut back to what the two-device run needs; the custodian source, murm bind port, named-pieces row format and directory store are withdrawn.

- **D72. The bind port and the piece record come back (Mark,
  2026-12-04):** "Those are just defects. Those are defects. Yeah, I'm
  about that", on a listed peer address going stale at restart and the
  piece list sitting in a loose JSON file beside the library; and on the
  split across his own machines being the point of the stack, "I agree
  on number 2. That's true." murm's transport takes a fixed port (murm
  `0d9dd7d`) and the host's settings file a port key (D66 stands again).
  The piece list is stored in the library, the smallest change that
  removes the loose file, in place of D67's general format. The
  custodian source (D65) and the directory store (D68) stay withdrawn.

  Links: refines D71; summary the murm bind port and a library record of the piece list are restored as defect fixes; the custodian source and directory store stay withdrawn.

- **D73. The rest of P6 is on hold, and Parakeet goes first (Mark,
  2026-12-23):** "Yeah, sure. Sounds like a plan.", to fixing the
  60-second stage call limit now and holding the rest, since the split is
  so far slower than one machine. On hold: the host binary mounting a
  stage service, the coordinator, and the pieces sent by the courier.

  Links: refines D71; summary the stage call limit is fixed and the rest of P6 (host serving, coordinator, courier delivery) is on hold behind Parakeet.

No `doctrine.md` exists in this repository yet, so these are recorded as
cases without a statement to file them under (DOC_POLICY §11).

## Open forks

Fork 1 (how experts are held on the GPU) is closed by D18: as stored,
through Burn's packed tensors (F16). It rests on a path `supports_dtype`
denies in Burn 0.23.0-pre.3, and is measured so far on the down matrix
only; the gate-and-up matrix and whole-model speed are measured in P3.

Fork 2 (the transformers licence) is closed by F10.

Fork 3 (what P5 is measured against) is closed by D38: vLLM's drafter is
the port source, checked against a separate PyTorch transcription (F27).

## Phases

### P0. Read the reference, fix the gap list
Read the chosen reference's forward pass and replace every "inferred from
names" row in F2 with what the code does.
- Done when: each part in F2 has its exact computation written in Findings
  with a reference location, and anything F2 missed is added.
- Needs: nothing open (fork 2 closed, F10).
- State (2026-12-02, F11): done for the text decoder. The vision tower is
  read before P4; the prediction head has no reference (fork 3).

### P1. Config, tokenizer and weights load
The nested config parses into its own config type; the tokenizer loads; every
tensor in the checkpoint is read or refused by name.
- Done when: the checkpoint loads with no unread tensor, and a tokenizer
  round trip matches the reference on a fixed text set.
- Needs: P0 (D13).
- State (2026-12-02, F13): done. The prediction head's file is not read
  (fork 3), and the chat template is not rendered yet.

### P1g. GGUF reader (D9)
A GGUF import path for the families esp already runs, beside the safetensors
one. Independent of the Inkling body; it shares P1's quantized-import seam.
- Done when: a published Qwen3 GGUF loads and generates, its tensors are read
  or refused by name, and its output is compared with the same model through
  esp's own conversion, the difference recorded.
- Needs: fork 1, since both readers land on the same question of what Burn
  executes.
- State (2026-11-30, F8, F9): done for the Qwen3 architecture. Compared with
  the original checkpoint on the CPU (F8) and, imported as Q4Block32 beside
  the original's own import, as Q4Block32 and as Q8Block32, on the GPU (F9).

### P2. Text decoder, CPU parity
The looped text decoder on the CPU backend: relative-position attention with
its sink, gate, clips and convolutions; the residual attention blocks; the
128-expert router; three passes over layers 6–18; the final soft-cap.
- Done when: on a tiny random-weight model made by the reference, next-token
  logits match within a stated tolerance and greedy continuations match
  token for token; and on the real checkpoint, run through the reference
  with weights paged from disk, the same holds on fixed prompts (D15).
- Needs: P1.
- State (2026-12-02, F14, F15): done. 1.7e-5 on the small model and 3.8e-5
  on the published checkpoint, token for token on both. The reference ran
  in float32 with its expert module reading from the file (F15), not
  through its own disk offload.

### P3. Text decoder on the laptop GPU, as a provider
The same body on wgpu within 8 GB of VRAM, wired to `InferenceProvider`.
- Done when: the P2 parity checks pass on the GPU, peak VRAM is recorded, a
  durable request replays, and the decision driver can select the provider.
- Needs: P2, D18, D19, D20, D21, D23.
- Done 2026-12-03 (F17, F18, F21).

### P4. Vision input
The 23-layer vision encoder and projector, and an image input path in esp.
- Done when: image-and-text prompts match the reference's next-token logits
  within the P2 tolerance.
- Needs: P3, D24 to D37.
- Done 2026-12-03 (F22 to F26).

### P5. The multi-token-prediction head
`mtp.safetensors` loaded and used as the reference uses it.
- Done when: its outputs match the reference, and what it buys (tokens per
  second, or nothing at inference) is measured and recorded.
- Needs: P3, D38 to D51, D63, D64. Done 2026-12-04 (F33); the D63 resume test is still to be written.

### P6. Split across devices
The model run through Distillery's mesh host across two devices.
- Done when: a two-device run produces the same tokens as the single-device
  run, receipted.
- Needs: P3, P5's rewind and drafting (F29), D52 to D62, D69 to D72.
- State (2026-12-23, F36, F37): a harness run matches on a short and a
  longer prompt. On hold (D73): the host binary, the coordinator and
  courier delivery are not done.

## Findings

- **F1 (2026-11-20).** The checkpoint is one 19,526,019,168-byte safetensors
  file plus a 635,801,416-byte `mtp.safetensors`, with `tokenizer.json`, a
  tiktoken model and a chat template. The card states Apache-2.0, a 1M-token
  context window, and recommends 32 GB or more of VRAM.
- **F2 (2026-11-20).** Gap against esp's llama-family body, from
  `config.json` and tensor names (inferred where marked):
  - Config: nested `text_config`, `vision_config`, `mtp_config`. esp refuses
    a nested `text_config` and any `model_type` outside its list
    (`crates/esp/src/infer/decoder/config.rs`, `refuse_foreign`).
  - Positions: no RoPE in the text decoder. Learned relative position,
    `d_rel` 16, `rel_extent` 1024 (`wr_du`, `rel_logits_proj`). Inferred.
  - Attention: 24 heads, 8 key-value heads, head width 128; 20 of 24 layers
    are local with a 1024-token window. Adds L2 clips on queries and
    relative terms, an attention sink projection, an attention gate, value
    normalization, and kernel-4 convolutions on keys, values and the
    attention and MLP inputs (`k_sconv`, `v_sconv`, `attn_sconv`,
    `mlp_sconv`). Inferred.
  - Residual: `attn_res` holds learned queries per layer and an output
    query, in blocks of 6 layers. Inferred.
  - Experts: 128 routed, 8 per token, no shared expert, width 1152, gate
    bias, route scale 8, soft-caps on the gate and up projections, fused
    `w13` and `w2` tensors. esp's `moe.rs` implements Qwen2 routed plus
    shared experts.
  - Loop: layers 6–18 run 3 passes with a rank-64 gate; 48 layer
    applications per token.
  - Logits: final soft-cap 30. esp refuses `final_logit_softcapping`.
  - Vision: 23 layers, width 1024, patch 20, temporal patch 2, projector
    width 4096. esp has no image path.
  - MTP: 3 layers, block size 8, Markov rank 256, reading layers 5, 23, 41
    and 48. Its role at inference is unread.
- **F3 (2026-11-20).** Weights are NVFP4 and MXFP8 (`quantization_config`,
  `hf_quant_config.json`), with `_scale`, `_amax` and
  `_outer_scale_denominator` tensors beside expert weights. esp's
  `WeightFormat` is F32, F16, Bf16, Q8Block32 and Q4Block32
  (`crates/esp/src/infer/decoder/weight_format.rs`).
- **F4 (2026-11-20).** What carries over: the safetensors loader, streamed
  expert reads, the KV cache, sampling, constrained decoding and the
  provider seam. Constrained decoding needs a ByteLevel decoder
  (`crates/esp/src/infer/decoder/constraint.rs:123`); Inkling's tokenizer
  type is unchecked.
- **F5 (2026-11-20).** The laptop has an RTX 4060 Laptop GPU with 8188 MiB
  of VRAM and 31.2 GB of RAM. GGUF derivatives exist from 7.8 GB (IQ1_S) to
  22.9 GB (Q8_K_XL), 16.6 GB at Q4_K_M (`unsloth/Inkling-2-Mini-GGUF`);
  esp does not read GGUF.

- **F6 (2026-11-20).** esp's `Q4Block32` and `Q8Block32` are Burn's
  `QuantScheme` (`QuantValue::Q4S` / `Q8S`, `QuantStore::PackedU32`, blocks
  of 32 with an f32 scale), made at import by per-block absolute-maximum
  rounding with no calibration data, and stored as U8 tensors inside
  safetensors (`crates/esp/src/infer/decoder/weight_format.rs`, `scheme`,
  `convert_artifact`). No design document records why this was chosen over
  an outside format; the commit that added it (`68aebeb`) has no body.

- **F7 (2026-11-28).** What Burn executes of the float-quantized formats,
  measured on this machine with a scratch probe (a 64 by 128 weight quantized
  on the CPU backend, moved, and multiplied by three rows; RTX 4060 Laptop
  GPU through wgpu on Vulkan). On 0.23.0-pre.2:
  - CPU (flex): Burn's Q4S in blocks of 32, NVFP4 (`E2M1` values, 16-wide
    `UE4M3` block scales, an `f32` per-tensor scale), MXFP4 (`E2M1`, 32-wide
    `UE8M0`) and MXFP8 (`E4M3`, 32-wide `UE8M0`) all quantize and multiply.
    Largest absolute error against values up to 1.20: 0.24, 0.21, 0.13 and
    0.03.
  - GPU: Q4S works. For NVFP4, MXFP4 and MXFP8 `supports_dtype` answers
    false, and each panics when forced, under `PackedNative`, `PackedU32` and
    `Native` storage.
  On Burn `main` at `f2d5ed45` (118 commits past pre.2, with CubeCL
  `027e0455`): the CPU results are identical; on the GPU NVFP4 stored as
  `PackedU32` multiplies correctly (error 0.21, as on the CPU) while
  `supports_dtype` still answers false for it, and NVFP4 stored natively,
  MXFP4 and MXFP8 still panic.
  Reading the source had suggested otherwise: pre.2 defines these values and
  two-level schemes, and its GPU matmul has a path that dequantizes a
  two-level input first. That path is not reachable on plain wgpu here. The
  pull request that reads NVFP4 packed (#6440) says it was run on Metal and
  not on plain wgpu.

- **F8 (2026-11-29).** The GGUF reader as built (`crates/esp/src/infer/gguf/`,
  feature `gguf`, no model runtime). `Gguf::open` reads versions 2 and 3,
  bounds every count and length by the size of the file before allocating,
  and refuses duplicate keys or tensors, misaligned or out-of-file data and
  any tensor type outside D11 by name. `convert_to_directory` writes the
  `config.json`, `tokenizer.json`, `tokenizer_config.json` and an f32
  `model.safetensors` the existing importer reads, one tensor in memory at
  a time, so the executed layout is still chosen at import (burn-shape
  statement 3). An architecture key or tensor it does not place is refused
  by name. Converted today: architecture `qwen3`, tokenizer model `gpt2`
  with pre-tokenizer `qwen2`.
  Measured on `Qwen/Qwen3-0.6B-GGUF` Q8_0 (310 tensors: Q8_0 and F32) and
  `unsloth/Qwen3-0.6B-GGUF` Q4_K_M (168 Q4_K, 29 Q6_K, 113 F32), against the
  original bf16 checkpoint:
  - Weights, relative RMS difference per tensor: Q8_0 median 0.9%, worst
    2.0%; Q4_K_M median 7.2%, worst 7.6%.
  - Config: every field written equals the original.
  - Tokenizer: 13 texts (306 tokens) covering whitespace, contractions,
    digits, code, accents, CJK, emoji and the special tokens encode and
    decode identically. An added token's `special` flag can differ, since a
    GGUF records it by how the token looks; encoding is unaffected.
  - Generation on the CPU backend, one chat prompt: both files choose the
    same next token as the original; the largest score difference is 0.96
    (Q8_0) and 4.58 (Q4_K_M). Twelve greedy tokens: "Paris" from the
    original and Q8_0, "Paris." from Q4_K_M.
  The unsloth file has no beginning-of-text token id, which is carried as
  absent. Q4_0 and Q5_K are checked on hand-built blocks only; no real file
  of either was fetched. The reference reader in qwen3-burn interleaves
  Q4_0 nibbles pairwise, where llama.cpp puts the low nibbles in values 0
  to 15 and the high in 16 to 31; this reader follows llama.cpp.

- **F9 (2026-11-30).** The converted files in esp's executed 4-bit layout
  (Q4Block32) on the laptop GPU, beside the original checkpoint imported
  the same way (`crates/esp/tests/gguf_qwen3_formats.rs`, 423 s). Four
  chat questions, next-token scores over the whole vocabulary:

  | Compared | Same first token | Score RMS | Largest |
  | --- | --- | --- | --- |
  | original Q4Block32 vs original at full precision (CPU) | 4/4 | 1.47 | 8.25 |
  | Q8_0 file as Q4Block32 vs original Q4Block32 | 4/4 | 1.05 | 6.58 |
  | Q8_0 file as Q4Block32 vs full precision | 4/4 | 1.54 | 7.77 |
  | Q4_K_M file as Q4Block32 vs original Q4Block32 | 4/4 | 2.28 | 11.51 |
  | Q4_K_M file as Q4Block32 vs full precision | 4/4 | 2.15 | 11.74 |

  The Q8_0 file lands as near the original's own 4-bit import as that
  import is to full precision: esp's 4-bit step is the larger error, the
  GGUF's 8-bit one adds little. The Q4_K_M file is quantized twice (its
  own 4 bits, then ours) and moves about half as far again. Sixteen greedy
  tokens: every run answers "Paris." and 42; the Q8_0 file's text matches
  the original's 4-bit import on three questions of four word for word;
  the Q4_K_M file names Saturn as the largest planet where the others say
  Jupiter.

  The same run as Q8Block32 (349 s; added 2026-12-02):

  | Compared | Same first token | Score RMS | Largest |
  | --- | --- | --- | --- |
  | original Q8Block32 vs original at full precision (CPU) | 4/4 | 0.11 | 0.61 |
  | Q8_0 file as Q8Block32 vs original Q8Block32 | 4/4 | 0.19 | 0.97 |
  | Q8_0 file as Q8Block32 vs full precision | 4/4 | 0.16 | 0.95 |
  | Q4_K_M file as Q8Block32 vs original Q8Block32 | 4/4 | 0.79 | 4.39 |
  | Q4_K_M file as Q8Block32 vs full precision | 4/4 | 0.81 | 4.59 |

  In the 8-bit layout each file keeps the distance it had as decoded
  floats (F8: largest 0.96 and 4.58), and the Q4_K_M file says Jupiter:
  its wrong answer above came from the second 4-bit rounding, not from
  the file. A 4-bit GGUF is better imported as Q8Block32, or the 4-bit
  layout made from an 8-bit or float file of the same model.

  Correction: this entry's first version, and commit `7e6f0e6`, said the
  laptop GPU executes only the 4-bit layout. That misread F7, which
  measured the float-quantized formats; Q8Block32 runs on this GPU.

- **F10 (2026-12-02).** The reference and the sizes. The port source D5
  names is in `huggingface/transformers` at
  `src/transformers/models/inkling2_loop` (also `inkling`, `inkling2`);
  that repository is Apache-2.0. The model repository ships no code of its
  own. From `config.json`: hidden size 2304, expert width 1152, 128
  experts in each of 24 layers. One expert is 3 x 1152 x 2304, about 8.0M
  weights; all experts are 24.5B of the 26.4B, 93%. The other 1.9B
  (attention, norms, routers, embeddings, vision, 463M of it the token
  embedding) take about 2 GB as Q8Block32 and 4 GB as f16, so they fit in
  8 GB either way and the fork is about how many experts stay cached
  beside them.

- **F11 (2026-12-02).** P0: the text decoder as the reference computes it.
  Read from `huggingface/transformers` at commit `d1ef0a3f`:
  `src/transformers/models/inkling2_loop/modeling_inkling2_loop.py` (M,
  with line numbers), `conversion_mapping.py` (C) and
  `core_model_loading.py` (L). This replaces every "Inferred" row of F2.
  - **What is stored how** (`hf_quant_config.json`). Only expert weights
    are quantized: NVFP4 in layers 0 to 19, MXFP8 in layers 20 to 23.
    Everything else is bf16, except the residual queries, the message
    queries and the router bias, which are f32. F10's 1.9B non-expert
    weights are therefore 3.9 GB as stored.
  - **The reference does not execute the stored formats.** It decodes
    experts to bf16 at load (L 772, marked temporary). NVFP4: two codes a
    byte, the even element in the low nibble, from the table 0, 0.5, 1,
    1.5, 2, 3, 4, 6 and their negatives; times a float8 scale per 16
    values; times `amax / outer_scale_denominator` per expert. MXFP8:
    float8 values times `2^(scale - 127)` per 32 values. So the parity
    reference of D5 is the bf16 rounding of the stored values, and P2's
    tolerance is against that, not against the stored values themselves.
  - **Names** (C 429, C 2745). `w13_weight` holds gate and up rows
    alternating (gate i at row 2i, up i at row 2i + 1); the reference
    regroups them on dimension 1 into every gate row then every up row
    of one `[experts, 2 x 1152, 2304]` tensor and splits it in half. `w2_weight` is `[experts, 2304, 1152]`. `unembed` is padded
    to 201024 rows and cut to 200058. `attn_queries.{i}` belongs to layer
    i + 1. The two `middle_cycle_cross_pass` tensors merge into
    `[12, 4, 2304]` in the order query, key, value, MLP. `controllers.*`
    are the message gates. The rest are renames (`wq_du` to the query
    projection, `wr_du` and `rel_logits_proj` to the position bias,
    `gate_attn` to the output gate, `attn_sink_proj`, the four `sconv`).
  - **Embedding** (M 1284): lookup, then a weighted RMS norm. Input and
    output embeddings are separate tensors.
  - **Layer kinds** (M 1331). Layers 5, 11, 17 and 23 are full attention;
    the other 20 are sliding with a 1024-token window. Layers 6 to 17 are
    loop layers. Layers 0, 6, 12 and 18 are block boundaries.
  - **Block states and residual queries** (M 872, M 900). There is no
    plain residual stream across blocks. `block_states` is a growing list
    of saved layer inputs, one appended at each boundary. Each layer after
    the first builds its attention input by a one-query attention over
    `block_states` plus the running state: unweighted RMS norm, scores
    `query . state / sqrt(2304)`, softmax, weighted sum (f32). Full layers
    use three queries, giving separate query, key and value inputs, each
    with its own input norm. The MLP input is built the same way with its
    own query. Inside a block the layer input is added back after
    attention; at a boundary it is not, and the input joins the list
    instead. The final hidden state is one more such query, then a norm.
  - **Attention** (M 503 to 772). Query: linear, a learned per-head scale,
    an L2 clip at 22.63, and in full layers a factor
    `1 + 0.1 ln(max((pos + 1) / 8192, 1))`. Key: linear, a short
    convolution, an L2 clip at 22.63, no learned scale. Value: linear, a
    short convolution, an unweighted RMS norm. 24 query heads over 8
    key-value heads of width 128, scores scaled by `128^-0.5`.
    Position bias (M 241): a linear to 24 x 16, scale, L2 clip at 8 (and
    the log factor in full layers), times a `[16, extent]` table, read at
    the backward distance; zero outside 0 to extent - 1 (extent 1024 in
    both kinds). Sink (M 134): a linear to one extra score per head and
    query, appended before the softmax and dropped after it, so attention
    can sum to less than one. Output (M 576): the attention output is
    multiplied by the sigmoid of a linear of the layer input, then
    projected. No rotary positions anywhere.
  - **Short convolutions** (M 385, M 441). Causal, depthwise, kernel 4.
    Static form (sliding keys and values, and after attention and after
    the MLP in every layer): `(conv(x) + x) / sqrt(5)`, in f32. Dynamic
    form (full-layer keys and values): the taps are a static
    `[4, channels]` weight plus per-token taps projected from the layer
    input, shared within a head; `(sum + x) / 3`. Tap 0 is the current
    token. Each needs the last 3 inputs kept per layer and per
    convolution: four conv states a layer, beside the keys and values.
  - **Experts** (M 804 to 869, M 1196). Router in f32: a linear to 128
    scores, sigmoid, top 8 of `score + bias`; weights are the unbiased
    scores normalized to sum to one, times 8. Expert:
    `down(cap4(gate) x sigmoid(gate) x cap25(up))`, where
    `cap_c(x) = c tanh(x / c)` and the sigmoid sees the raw gate. Outputs
    are summed in f32.
  - **Layer order** (M 920): input by residual query; norm; attention;
    convolution; add back (or not, at a boundary); MLP input by residual
    query; norm; experts; convolution; add to the post-attention state.
  - **The loop** (M 1394 to 1491). Layers 0 to 5 run once. Layers 6 to 17
    run three times; passes two and three restart from the state and
    block list as they stood before the loop, not from the previous
    pass's output. What a later pass receives from the previous one is a
    message per loop layer: four queries (query, key, value, MLP) attend
    over the previous pass's block states and final state (M 147). Each
    message enters through a gate (M 81):
    `(1 - tanh(F g)) x state + tanh(G g) x message`, with `g` a rank-64
    projection of the two normalized and concatenated. Each pass keeps its
    own keys, values and conv states, so a cache holds 24 + 2 x 12 = 48
    layer slots. Layers 18 to 23 then run once.
  - **Logits** (M 1577): linear to 200058, then `30 tanh(x / 30)`.
  - **Missed by F2:** the block-state list replacing the residual stream;
    the log scaling of queries past position 8192; the value RMS norm;
    the normalized embedding; restart-from-pre-loop with messages; the
    per-pass cache slots; and that the reference decodes experts to bf16.
  - **Not read:** the vision tower, which is
    `src/transformers/models/inkling2` (model type `inkling2_vision`), and
    image merging beyond its outline: image features replace the
    embeddings at token 200054 (M 1700). Read before P4.
  - **No reference:** transformers does not load or use `mtp.safetensors`
    (no occurrence of `markov_rank` in the repository). Open fork 3.

- **F12 (2026-12-02).** The checkpoint on disk and what it holds.
  `model-00001-of-00001.safetensors` is in `models/inkling-2-mini/`
  (ignored), 19,526,019,168 bytes, SHA-256 `65e60f51...523539d1`, equal to
  the hub's. Its header lists 1244 tensors: 3.85 GB bf16, 10.32 GB `U8`,
  5.35 GB `F8_E4M3`, 1 MB f32.
  - NVFP4 layers (0 to 19): `w13_weight` `U8 [128, 2304, 1152]`, two codes
    a byte, with `w13_weight_scale` `F8_E4M3 [128, 2304, 144]`, `amax`
    `f32 [128]` and a one-element denominator; `w2_weight`
    `U8 [128, 2304, 576]` with scale `[128, 2304, 72]`. 573 MB a layer,
    4.5 MB an expert.
  - MXFP8 layers (20 to 23): `w13_weight` `F8_E4M3 [128, 2304, 2304]` with
    a `U8 [128, 2304, 72]` scale; `w2_weight` `[128, 2304, 1152]` with
    scale `[128, 2304, 36]`. 1051 MB a layer, 8.2 MB an expert.
  - Text weights outside the experts are about 55 MB a layer in bf16, plus
    926 MB each for the input and output embeddings. The vision tower is
    about 0.6 GB.
  - Tokenizer: byte-pair encoding, 199,998 entries and 60 added tokens, a
    split-pattern pre-tokenizer and a ByteLevel decoder, so constrained
    decoding's requirement (F4) is met. The end token is
    `<|content_model_end_sampling|>`.
  - The reference whole needs about 53 GB once experts are bf16
    (24.5B x 2 bytes, plus 3.9 GB); the laptop has 32 GB. D15 follows.
  - No Python on this machine has torch or transformers; the earlier
    fixtures record torch 2.14.1 and transformers 4.57.6 from an
    environment no longer present. transformers 5.25.1 (2026-12-02) is the
    first release after the model was added (2026-11-21). D16 follows.
  - `safetensors` 0.8.0, which esp builds with, names `F8_E4M3`.

- **F13 (2026-12-02).** P1 as built (`crates/esp/src/infer/inkling/`,
  feature `inkling`; nothing executes). `InklingConfig` parses the nested
  config with every struct refusing unknown fields, and refuses by name
  the values that select an unread path (biases, shared experts, a
  variable loop). `names::expected` derives every tensor's name, type and
  shape from the config; `Checkpoint::open` compares the file's header
  with that table whole, so an extra, missing, mistyped or misshapen
  tensor is refused by name. A layer's expert format is read from the
  type of its `w13_weight`: NVFP4, MXFP8, or plain floats (what the
  reference writes for a model it built, needed for D15's tiny fixture).
  `Checkpoint::expert` reads one expert by byte range and decodes it to
  f32 in the reference's order of operations.
  Measured on the published checkpoint
  (`crates/esp/tests/inkling_checkpoint.rs`, fixture from
  `reference_inkling.py` with torch 2.15.0, transformers 5.25.1,
  tokenizers 0.23.3):
  - Five experts (layers 0, 7, 19 NVFP4; 20, 23 MXFP8), both tensors each:
    rounded to bf16 they hash equal to the reference's own decoding.
  - Tokenizer: 13 texts (143 tokens) encode and decode identically through
    the `tokenizers` crate esp already uses.
  - All 1244 tensors read: 26,388,641,280 values, all finite, 140 s in a
    release build. One expert is 12 ms to read and decode on average
    (3072 experts and 3.9 GB of floats in 140 s).

- **F14 (2026-12-02).** P2, first half: the text decoder runs in f32 on the
  CPU backend and matches the reference on the small model
  (`crates/esp/tests/inkling_tiny.rs`, not ignored, 3 s).
  - The fixture (`reference_inkling_tiny.py`, 730 KB under
    `tests/fixtures/inkling_tiny/`): hidden 32, 24 layers with the loop over
    6 to 18 as published, 4 experts with 2 per token, a window of 16 and a
    full-attention bias table of 12 against a 40-token prompt, so the
    window, the table's edge, the position scale, the clips and the caps all
    act. The reference builds it, writes it under the checkpoint's own names
    and reloads it through its own loader to the same scores. The config is
    in the published schema and the tensor types are the published ones.
  - Conditioning. The model is 48 layer applications deep and routing is a
    hard top-k. Measured on the reference alone: a 1e-5 change to the input
    moves the scores by 1e-3 with mild weights and by 1 or more when a router
    tie flips; with weights at 1.5 over the square root of the fan-in the
    reference differed from itself by 0.8 between a cached and a whole read.
    The fixture therefore uses 0.7, a router scale of 2, and the first seed
    (8305) whose closest routing decision is 2.3e-4 clear and whose closest
    greedy choice is 4.5e-2 clear. There the reference differs from itself
    by 4e-6.
  - Result. Whole prompt, 40 rows of 37 scores: 1.7e-5 from the reference.
    The prompt in pieces of 1, 2, 5, 17 and 15 tokens with one expert held
    in memory at a time: 2.0e-5. Twelve greedy tokens, one read each: the
    same tokens, scores 6.4e-6 apart. The test's tolerance is 1e-4.
  - As built. `InklingModel` holds every weight but the experts as f32
    tensors (7.7 GB for the published model). Experts are decoded from the
    file when a token is routed to them and kept up to
    `InklingSettings::expert_cache_bytes`, least recently used first out;
    this is P2's means of running on the CPU, not an answer to fork 1.
    `InklingState` has one slot per layer application (48): keys and values
    (a sliding layer keeps the last `window - 1`) and four convolution
    tails. `InklingModel` implements `Body`; `rewind` starts over.
  - Not done: the chat template, a provider.

- **F15 (2026-12-02).** P2, second half: the published checkpoint on the CPU
  matches the reference (`crates/esp/tests/inkling_scores.rs`, ignored;
  fixture from `reference_inkling_scores.py`).
  - How the reference was run. In float32, not its documented bf16: in bf16
    it rounds each decoded expert to bf16 and computes in bf16, while esp
    keeps the decoded values and computes in f32, so only float32 is
    comparable. Its own disk offload would have written 49 to 98 GB, so its
    expert module alone is replaced by one with the same forward pass that
    reads an expert from the file when a token is routed to it, decoding with
    the reference's own load-time operation in float32. Its loader reports
    the expert tensors as unexpected and loads the rest in 9 s. The file is
    read by byte range; mapping it failed for want of commit memory while
    another process held 42 GB.
  - Four prompts (5, 37, 23 and 24 tokens: prose, Rust, a fact, and the chat
    template with its special tokens), each with eight greedy tokens read one
    at a time. Compared at every position on the reference's five top scores
    and fifteen fixed columns.
  - Result. Scores at most 3.8e-5 apart on the prompts and 2.8e-5 on the
    continuations; every greedy token the same (" Paris.", "// 55",
    " Neil Armstrong.", and the opening of a thinking block). The
    reference's closest routing decision was 2.8e-6 clear of a tie and none
    flipped. The test's tolerance is 1e-3.
  - Cost on this laptop's CPU with 4 GB of experts held: 7 s to load, 59 to
    161 s for a prompt, 13 to 15 s a token after it. The reference took 191
    to 613 s a case.

- **F16 (2026-12-02).** Fork 1 measured on Inkling's own experts
  (`crates/esp/tests/inkling_expert_layouts.rs`, ignored; RTX 4060 Laptop
  GPU, wgpu on Vulkan, Burn 0.23.0-pre.3, release). Sample: 12 NVFP4
  experts (layers 0, 7, 19) and 8 MXFP8 (layers 20, 23), experts 0, 37, 71
  and 127 of each. Three runs; error figures were identical across them and
  timings moved 2 to 16%.
  - esp's layouts, from the f32 decoding. Output error is the expert's
    answer on 64 unit-RMS rows on the GPU against f32 on the CPU, relative
    RMS, worst over the sample:

    | layout | MB an expert | weight error | output error | convert and upload | 8 experts, one row |
    |---|---|---|---|---|---|
    | f32 | 31.9 | 0 | 1.6e-6 | 95 to 113 ms | 5.6 to 6.4 ms |
    | f16 | 15.9 | 0 (MXFP8), 2.9e-4 (NVFP4) | 7.1e-4 | 84 to 94 ms | 2.6 to 3.1 ms |
    | Q8Block32 | 9.0 | 5.8e-3 | 1.1e-2 | 91 to 103 ms | 3.2 to 3.6 ms |
    | Q4Block32 | 5.0 | 1.1e-1 | 2.0e-1 | 111 to 120 ms | 3.2 to 3.3 ms |

    Half of an esp layout's upload time is the conversion on the host.
  - Burn's own schemes on this GPU, pre.3: NVFP4 and MXFP8 multiply
    correctly stored as `PackedU32`; `PackedNative` and `Native` panic for
    both; `supports_dtype` answers false for all of them, the working ones
    included. This replaces F7's GPU result, which was pre.2.
  - Requantizing the f32 decoding with Burn's `quantize_dynamic` is exact
    for MXFP8 and lossy for NVFP4 (weight error up to 1.0e-1, output error
    up to 1.7e-1: Burn picks other scales than the file holds), and takes
    220 to 360 ms an expert on the host. 8 experts on one row: 4.1 to 7.6
    ms, with f32 activations.
  - Built from the file instead. `TensorData::quantized` (burn-std,
    `data/tensor/base.rs`) takes codes, block scales and the tensor scale.
    The file's layout is Burn's: even element in the low nibble, blocks
    along the input dimension, scales row by row, the expert's factor as
    the tensor scale. Through a new `Checkpoint::stored_matrix`, for the
    down matrix (`[2304, 1152]`) of four experts of each format: Burn's
    decoding equals esp's to 3e-8 (NVFP4) and exactly (MXFP8), the GPU
    product is 6.7e-7 from f32, and the build takes 12 ms (NVFP4) and 6 ms
    (MXFP8) against 91 and 74 ms requantized. The constructor wants one
    byte per value, so the nibbles are unpacked and Burn packs them again.
  - Not measured: the gate-and-up matrix built from the file (its rows are
    stored alternating and would be regrouped first), the multiply time of
    tensors built from the file (the same kind of tensor as the requantized
    rows), and whole-model tokens per second, which needs the body on the
    GPU.
  - What the sizes mean in 8 GB: the other weights take 3.85 GB as half
    floats. One token is routed to 8 experts in each of 48 layer
    applications, so up to 384 expert uses. In 3.5 GB: about 220 experts as
    half floats, 390 as Q8Block32, and all 2560 NVFP4 experts would need
    11.5 GB as stored, so about 700 of them fit.
- **F17 (2026-12-02).** What P3 stands on, measured on the RTX 4060
  Laptop (wgpu, Vulkan, release) by `tests/inkling_gpu_probe.rs` and by
  `tests/inkling_tiny.rs` with `ESP_INKLING_DEVICE=gpu`.
  - The body as written runs on the GPU unchanged. The small model in f32
    is 1.7e-5 from the reference on the whole prompt, 1.7e-5 in pieces and
    8.1e-6 on the continuation, with the twelve greedy tokens the same,
    inside the CPU tolerance of 1e-4. It takes 32 s against 0.2 s on the
    CPU: the model is too small for the GPU to pay, so this says nothing
    about speed.
  - A whole expert built from the file, both matrices, with the
    gate-and-up rows regrouped on the host (0.8 to 1.2 ms): Burn's decoding
    is 3.4e-8 (NVFP4) and exact (MXFP8) against esp's. Regroup, build and
    upload take 36 ms (NVFP4, 4.48 MB) and 26 ms (MXFP8, 8.21 MB) an
    expert. The first upload of a kind costs about 0.5 s once.
  - Expert output against f32 on the CPU: 1.5e-6 with f32 activations,
    5e-4 to 6e-4 with half-float activations. One layer application
    (8 experts, read back) takes 2.4 to 3.3 ms for one row and 5.7 to
    7.6 ms for 32 rows, with no steady difference between the two
    activation types (runs differ by about 20%).
  - An ordinary bf16 weight (`[3072, 2304]`): held as f32, 28.3 MB, error
    9e-7, 0.31 ms a row; held as F16 with F16 activations, 14.2 MB, error
    2.9e-4, 0.36 ms; held as F16 and cast to f32 at each use, 14.2 MB,
    error 9e-7, 0.56 ms.
  - The output embedding as F16 (0.92 GB, 200058 rows) uploads in 0.7 s
    after 2.3 s on the host and multiplies one row in 5.8 ms.
  - Not measured: whether Burn computes in F16 or widens inside the
    kernel, peak VRAM of the whole body, tokens per second with real
    routing, and how often a token meets an expert that is not held.
- **F18 (2026-12-02).** The body on the laptop GPU under D18 to D20:
  `InklingSettings { expert_cache_bytes, ordinary, experts }`, where
  `InklingSettings::gpu(bytes)` holds ordinary weights as half floats cast
  at use and experts as stored, and the default stays f32 and decoded. The
  input table is bf16 in host memory on both devices. The expert cache is
  budgeted in the bytes each expert really holds and evicts before it
  builds.
  - The published checkpoint, `tests/inkling_scores.rs` with
    `ESP_INKLING_DEVICE=gpu` and 3 GiB of experts: the scores are at most
    3.4e-5 from the reference on the four prompts and every greedy token is
    the same, inside the CPU tolerance of 1e-3.
  - Peak VRAM 7718 MiB of 8188, sampled every 2 s over the run, with about
    1.5 GB in use by other programs before it started.
  - Load 14 s. Prompts of 5, 37, 23 and 24 tokens take 76, 99, 67 and
    86 s. A token takes 6.4 to 7.9 s, about half the CPU's 13 to 15 s.
  - The small model on the GPU with these settings: 1.8e-5 from the
    reference, the twelve greedy tokens the same. Its experts are stored as
    bf16, so it does not run the stored expert path; only the published
    checkpoint does.
  - Not measured: where a token's 7 s go. One layer application of held
    experts is about 3 ms (F17), which is 0.15 s over 48, so the rest is
    expert builds on misses, the cast at each use, or per-operation cost.
- **F19 (2026-12-02).** Where a GPU token's time goes, by
  `tests/inkling_gpu_profile.rs` over 17 steady tokens of the published
  checkpoint with 3 GiB of experts (logs in
  `Code/testing/distillery/profile_sync*.txt`).
  - A token takes 4.6 s with no added syncs and 7.0 s with a sync at each
    span edge; single tokens range from 3.0 to 15 s and the cause of the
    spread is not found. F18's 6.4 to 7.9 s was not reproduced.
  - Of the 384 expert uses in a token, 299 are held and 85 are not (hit
    rate 0.78). The prompt and 20 tokens touched 1511 of the 3072 experts
    and were still adding about 37 a token; 3 GiB holds about 700.
  - An expert that is not held costs about 41 ms: 2 ms to read, 38 ms to
    build on the host, 1 ms to upload. Of the build, Burn's
    `TensorData::quantized` is 35 ms (17 ms a matrix): it takes one byte a
    value and packs them again. That one call is 3.0 s of the 4.6 s token.
    Unpacking the nibbles is 0.18 s and regrouping 0.08 s.
  - Everything on the device (attention, expert products, widening,
    router, norms, the output table) is about 1 s a token together and
    does not split cleanly without syncs. Widening half floats is
    estimated at 0.03 to 0.1 s.
  - A token reads back from the device 50 times: the 48 router scores,
    the ids and the final scores.
- **F20 (2026-12-02).** D22 built. `stored.rs` copies an expert's codes
  and scales into Burn's packed bytes (codes, pad to 4 bytes, a scale
  byte each, pad, then NVFP4's factor) and uses `try_from_bytes_vec`; the
  file's nibble order and scale bytes are already Burn's.
  `tests/inkling_direct_bytes.rs` holds esp to Burn's layout: at the real
  shapes the bytes equal `TensorData::quantized`'s bit for bit, for both
  formats and both matrices. `InklingSettings` gains
  `expert_host_cache_bytes`, a second tier of built experts in host
  memory.
  - A steady GPU token: 2.04 s with no host tier, against 4.6 s (F19). A
    file miss is about 8 ms (4 ms read, 4 ms build) against 41 ms.
  - With a 4 GiB host tier, 2.14 s over the same 20 tokens: 38 of the 85
    device misses a token were host hits, rising from 24 to 74 across the
    run as the tier filled. No gain is shown at this length; a longer run
    was not made. The machine was at full CPU load from other work during
    both runs.
  - The published checkpoint with both tiers still matches the reference:
    at most 3.4e-5 apart, every greedy token the same.
  - Left in a token: about 0.7 s of reads and builds on misses and about
    1.3 s of everything else, not split.
- **F21 (2026-12-03).** The body as a provider, and P3's done-condition.
  - `inkling::open_provider(directory, settings, device, model_id,
    placement)` returns `DecoderProvider<InklingModel>` with the
    tokenizer's eos token and a literal prompt; the capability names how
    the weights are held. `inkling::chat_template(directory)` reads
    `chat_template.jinja`.
  - The template did not parse: line 129 wraps the assistant's text in
    `{% generation %}`, the reference library's training-mask marker, and
    minijinja 3.1 has a fixed statement list (D23). `chat::parseable`
    turns the pair into `if true` / `endif` in a copy, keeping each tag's
    whitespace control; `source_bytes` is still the shipped file. The
    shipped template then renders the reference's chat to the same text
    and the same token ids as case 4 of `inkling2_mini_scores.json`
    (`tests/inkling_chat.rs`, ignored, no weights read).
  - Durable generation holds on this body: `tests/inkling_durable.rs`, on
    the small model, pauses at every boundary of an 8-token run, greedy
    and seeded, and resumes to the same tokens and text.
  - Identity (D21): eidetic's `Hash::from_reader` already streams, so
    `distillery::decision::streamed_blob_id` wraps it with a 16 MiB
    buffer and gives the id `ManifestId::of_blob` gives the same bytes.
    The 19.5 GB file hashed in 10.1 s from the OS cache; a cold read was
    not timed.
  - `decision::inkling_gpu_decider` (feature `inference-inkling`) binds
    the provider with that identity. `tests/decision_inkling.rs`
    (ignored), release, 3 GiB of experts on the GPU: hash and load 23 s;
    a 60-token prompt and a two-answer schema decided `{"op":"keep"}` in
    9 tokens and 57 s; replay 0.8 s; a cut record and a narrower schema
    are refused. The grammar constraint works with this tokenizer.
  - The template adds its own system turn, "Thinking effort level: 0.9",
    after the caller's.
  - Not covered: the constrained path on the small model (its tokenizer
    is word-level), and the Qwen3 test's repeat-decision and
    too-few-tokens checks, left out for GPU time.
- **F22 (2026-12-03).** P4 assessed by reading the reference
  (`transformers/models/inkling2/` and `inkling2_loop/`), the checkpoint
  header and esp. Spot-checked here: the processor's `_preprocess`, the
  directory listing, `Body::read_embedded`, `GenerationRequest`.
  - The reference never resizes. An image is padded right and bottom to
    a multiple of 40 pixels (pad value -1 on the 0 to 255 scale), scaled
    as `(v - 127.5) / 127.5`, and cut into 40x40 blocks, one image token
    each: 320x240 is 48 tokens. RGBA is laid over an 8-pixel checkerboard
    (204, 153) in integer arithmetic. `temporal_patch_size` is unused.
  - Encoder: each block is four 20x20 patches through a bias-free linear
    1200 to 1024; a 32x32 position table sampled bilinearly to the patch
    grid; a class token; `ln_pre`; 23 pre-norm layers with layer scale,
    16 heads, axial 2D rotary positions on queries and keys, exact GELU;
    no final norm. The merger joins 2x2 patches (4096), linear, GELU,
    linear to 2304, no biases.
  - The rows replace the embeddings at every position holding id 200054,
    after `embed_norm`. The text decoder has no image-specific path.
  - The checkpoint holds 422 vision tensors, all bf16, 607.0 MiB, one
    contiguous range; `Checkpoint::open` already checks them and no model
    code reads them. The small fixture already holds a one-layer tower
    (26 tensors).
  - esp has no image type. `ChatMessage.content` is a string, and the
    checkpoint's template wants a list of parts for an image. The five
    prompt loops read ids only. A recorded prompt would show N
    placeholders and not pin the pixels (D25).
  - Not in `config.json`: the placeholder id (200054), rotary base
    (10000), activation, layer-scale start (D29). No
    `preprocessor_config.json` is in the local directory; the constants
    above are the installed library's defaults.
  - Burn pre.3 has `erf`, layer norm, gather and select on flex and
    wgpu (read, not run). Unmeasured: flex `erf` against torch, the layer
    norm's variance convention, image rows' effect on routing margins.
  - The GPU had 470 MiB free at F18's peak; the tower does not fit there
    beside the body at 3 GiB of experts (D26).
- **F23 (2026-12-03).** P4 at the model level, on the small model.
  `image.rs` (the image type and the reference's pad, scale and cut),
  `vision.rs` and `vision_position.rs` (the encoder and merger, f32),
  `vision_hold.rs` and `settings.rs` (D26, D27, D31 as settings:
  `vision` off, CPU or body; `vision_load` at open, on the first image or
  every image; `max_image_tokens`, 1024 until measured;
  `vision_score_bytes`, 64 MiB). `InklingModel::embed_with_images` puts
  encoder rows at the placeholder positions and refuses a count that
  does not match. `config.rs` takes D29's optional fields.
  - Fixture: `reference_inkling_tiny_image.py` runs the reference's own
    processor (D28; torchvision 0.29.2 and pillow 13.0.0 added to the
    reference environment) on two generated images, RGB 20x12 (15
    tokens, a 6x10 patch grid against a 2x2 position table) and RGBA
    10x7 with partial alpha (6 tokens, padded), in a 41-token prompt.
    The image seed is the first of 54 whose margins clear F14's bounds
    (routing 2.2e-4, choice 6.2e-2); weights and the existing fixture
    files are unchanged.
  - `tests/inkling_tiny_image.rs`, rerun here on the CPU, 7 pass: pixel
    blocks equal the reference's bit for bit (1008 values); encoder rows
    within 1e-5 (lane measured 7.7e-7); prompt scores and a 12-token
    greedy continuation within 1e-4 (lane measured 6.6e-6), token for
    token; the load and placement settings give the same rows; refusals
    for the limit, a wrong byte count, a count mismatch and encoder off.
    The lane also ran it with the body on the laptop GPU and the encoder
    on the CPU: 7 pass, scores within 6.5e-6.
  - Attention runs a head at a time in query chunks sized from
    `vision_score_bytes`.
  - Not yet run: the published checkpoint's 422 vision tensors and
    40-pixel blocks; the provider, request, template and record work.
  - `inkling_durable`'s commit-failure test failed once for the lane
    under four concurrent test binaries, message not captured; it passed
    in every later run, here included. Unexplained.
- **F24 (2026-12-03).** The published checkpoint with images, against
  the reference. `reference_inkling_image_scores.py` runs F15's method
  (f32, CPU, experts paged) with the reference's own processor and chat
  template on three prompts whose images are drawn by integer formulas
  and stored in `inkling2_mini_image_scores.json` (300 KB): RGB 160x120
  (12 image tokens, 36 in all); RGBA 95x70 with partial alpha, padded (6,
  32); RGB 80x80 and 120x40 in one prompt (4 and 3, 35).
  `tests/inkling_image_scores.rs` (ignored) compares every prompt
  position and an 8-token greedy continuation at F15's 1e-3.
  - CPU (lane's run): scores at most 2.1e-4, 4.6e-5 and 5.0e-5 apart,
    continuations at most 4.3e-5, every greedy token the same.
  - GPU, 3 GiB of experts, encoder on the CPU (rerun here, 133 s): 2.0e-4,
    3.1e-5 and 4.3e-5; continuations at most 5.2e-5; every token the
    same. VRAM peak 7712 of 8188 MiB (lane's sample).
  - The 12-token case is about five times further from the reference
    than F15's worst text prompt (3.8e-5) and five times inside the
    tolerance. Which stage adds it was not found.
  - The reference's routing margins are thinner than F15's 2.8e-6: 7.0e-7,
    1.5e-6 and 1.2e-7. The two-image case's is about one f32 step of a
    router score, so its agreement has nothing to spare; the script takes
    a variant number that redraws the pictures. Choice margins are 0.73
    or more.
  - Times on the GPU run: encoder 2.4 s for the first image (weights
    load included), 0.7 to 0.9 s after; prompts of 32 to 36 tokens 18 to
    31 s; 1.9 to 2.4 s a continuation token.
  - P4's done-condition as written is met. The image path through the
    provider (request, record, prompt loops, chat messages) is not built.
- **F25 (2026-12-03).** The image path through the provider (D25, D30,
  D32 to D36), rerun here.
  - `esp::infer::image`: `Image` and `PixelFormat`, feature-free. The
    hash is blake3 over `esp.image.v1 `, width and height as
    little-endian u32, a format byte and the pixels, taken when the image
    is made. It serializes as width, height, format and hash; equality
    compares those; a deserialized image holds no pixels until
    `with_pixels` gives bytes that match. Inkling's pad-and-cut stays in
    `inkling/image.rs`.
  - `GenerationRequest.images`, skipped when empty so old JSON is
    unchanged, zeroized with the prompt; `supply_images` fills a request
    read from a record. `decoder/prompt_images.rs` repeats each
    placeholder; the checkpoint's `prompt_ids` are the repeated ids and
    its request holds no pixels.
  - `Body::image_slot` and `Body::read_prompt`, both refusing by default
    (D36); the five prompt reads call `read_prompt`. The stub, GPU
    library, stage and fallback providers refuse images; the session
    provider forwards them to the provider it wraps.
  - `ChatMessage.content` is a string or parts (D35). The shipped
    template with an image part, repeated per D30, gives the reference's
    ids for F24's three cases (`tests/inkling_chat.rs`).
  - `tests/inkling_image_provider.rs`, small model, 7 pass: the
    reference's greedy continuation through the provider; pause and
    resume at every boundary, greedy and seeded; a resume with a changed,
    resized, swapped, missing or pixel-less image refused; a checkpoint as
    JSON under 4 KiB with no pixels.
  - distillery: `decide_until_with_images`, `replay_with_images`; a
    journal record with images carries `images/v1`, which old readers
    refuse; a record with a 320x240 image is under 8 KiB sealed.
    `tests/decision_inkling.rs` on the GPU: a 107-token prompt, 48 of
    them one image, decided in 9 tokens and 59 s; replay with the image
    0.8 s; a changed image, no image and a pixel-less record refused.
  - Not exercised: the score-recovery recompute with images, the async
    generate path with images, clippy over the probe fixtures.
  - Open: the journal's own resume of an image run (D37).
- **F26 (2026-12-03).** The journal's resume takes images (D37).
  `InferenceLane::resume_with_images(run, reason, images)` checks the
  caller's images against the record with `supply_images` before any
  journal append and sends the filled request only to the actor; the run
  table and journal keep size and hash. A mismatch gives
  `InferenceLaneError::Images` and the run stays paused.
  - A run reloaded with pixel-less images is no longer resumed on its own
    at reopen or at unlock; it waits for `resume_with_images`. Plain
    `resume` on it is refused.
  - `tests/inference_durable_images.rs`, rerun here, 2 pass: a two-image
    run closed mid-generation and reloaded from the redb file stays
    paused; swapped, changed, resized, too few and no images are each
    refused; the right images finish it with the uninterrupted run's
    tokens; no pixel run is found in the decoded records, evidence or
    checkpoint, with a positive control for the search. The sealed bodies
    are ciphertext, so the search of those shows little.
  - Not covered: the unlock skip has no test. A filled request dropped
    because the actor's channel is closed is not wiped; the live path is
    the same.
  - P4 is done: the model-level done-condition (F24) and the image path
    through the provider, decision driver and journal (F25, F26).
- **F27 (2026-12-03).** What the prediction head is, and where it is
  implemented. `mtp.safetensors` is a draft model for speculative decoding
  (DSpark, arXiv 2607.05147): one pass proposes 7 tokens and the main
  model checks them.
  - **The file.** 635,801,416 bytes, SHA-256 `7c3b6513...4b10a1d2`, equal
    to the hub's. 54 tensors, all bf16: three layers (`q_proj` 3072x2304,
    `k_proj`, `v_proj`, `k_proj_ctx`, `v_proj_ctx` 1024x2304, `o_proj`,
    `gate_proj` and `up_proj` 9216x2304, `down_proj`, five norms each),
    `fuse_weight` 4x4, `mask_embed`, `norm`, and the Markov head
    (`markov_w1` 201024x256, `rnn_proj` 768x5120 with bias, `hidden_out`
    2304x256 with bias, a norm).
  - **Where the code is.** `huggingface/transformers` main at `d10b4b48`
    has none (0 code-search hits for `markov_rank`, `rnn_hidden` and
    `mtp.safetensors`; `inkling` hits). `vllm-project/vllm` at `eca2dfec`
    (Apache-2.0) has it: `vllm/models/inkling2/nvidia/dspark.py`,
    `nvidia/ops/dspark.py`, `speculator.py`, `configs.py`. It runs on CUDA
    with Triton kernels and FlashInfer norms only. SGLang and llama.cpp
    (`src/models/dspark.cpp`, MIT) carry it too; neither was read in
    full. The files read are kept in `Code/testing/distillery/vllm-dspark/`
    with the commit.
  - **What it reads from the main model** (`nvidia/loop.py` 353 to 411):
    the running block state before layer visits 5, 23 and 41, counting the
    three loop passes (layer 5; layer 11 on pass 1; layer 17 on pass 2),
    and the final-norm output, four vectors of 2304 for each token the
    main model has read.
  - **Context.** Row `i` of `softmax(fuse_weight)` mixes the four, then
    layer `i`'s `dflare_norm`; `kv_proj_ctx` gives keys and values for
    every read token, the keys normed per head and rotated by position.
  - **The block.** The anchor is the newest token, not yet read by the
    main model: its normalized embedding, then 7 copies of `mask_embed`,
    at the next 8 positions. Three pre-norm layers; attention sees the
    context (the last 1024 positions before the block in layers 0 and 2,
    all of it in layer 1) and the whole block in both directions; the MLP
    is `silu(gate) * up`. A final norm, then the main model's output
    embedding gives base logits at the 7 mask positions.
  - **The Markov head.** A rank-256 state starts at zero. Each position
    takes `rnn_proj([state, markov_w1[previous token], hidden, f_rnn])`,
    where `f_rnn` is row 3 of the mix for the last read token; the three
    chunks give `state = sigmoid(g) * state + (1 - sigmoid(g)) * tanh(c)`
    and a latent `tanh(o)`. `hidden_out` folded into the output embedding
    turns the latent into a bias on the logits, which are then soft-capped.
    The previous token starts as the anchor and is then each drafted
    token.
  - **Rounding.** vLLM rounds to bf16 after each operation to match an
    unpublished implementation. The check here is in float32, as D15's
    was for the main model, so that rounding is not reproduced.
  - **Not read:** how vLLM's sampler accepts drafts by rejection
    sampling, and the DFlash base class's input preparation beyond its
    layout notes.
- **F28 (2026-12-03).** The prediction head's forward pass, in esp and
  in a separate PyTorch transcription (D38, D41). No generation loop uses
  it yet.
  - **The two readings.** `tests/reference_inkling_draft.py` is float32
    PyTorch written from vLLM's code, taking the four main-model states
    from the transformers reference by a hook before each of the 48 layer
    calls and after the final norm. `src/infer/inkling/draft*.rs` is the
    Rust, written from the same vLLM files without sight of the script.
  - **Small model.** `fixtures/inkling_tiny/` gains `mtp_config` in
    `config.json`, a random `mtp.safetensors` (54 tensors, seed 9102) and
    `reference_draft.json`; the other files are byte-identical. Drafts
    after 1, 5, 20 and 39 read tokens (window 16), rerun here: every
    drafted token equal; largest difference 1.6e-5 on the captured
    states, 5.6e-6 on the block's output, 6.3e-6 on the final logits,
    against 1e-4. The smallest choice margin is 3.2e-2. A prompt read in
    pieces drafts as one read whole.
  - **Vocabulary.** Drafts are chosen from the 200058 unpadded rows;
    `markov_w1` has 201024 rows and only those below 200058 are reached.
  - **What is kept.** With the setting on, each read token adds keys and
    values for the three head layers (local layers keep the last 1024
    positions), about 24 KiB in f32, and the newest token's Markov
    context. Off keeps nothing and `draft()` refuses.
  - **Published checkpoint, PyTorch only**
    (`fixtures/inkling2_mini_draft.json`, 218 to 302 s a prompt): the
    leading drafts that equal the main model's own greedy continuation
    are 2, 1, 1 of 7 on the three raw-text prompts and 5 of 7 on the chat
    prompt. Two raw-text drafts repeat a token where the main model moves
    on. Whether that is the head outside chat format or a shared misread
    of vLLM is not settled; both readings agree, which does not test it.
    The acceptance rate over a chat generation will.
  - **Not done:** the Rust has not loaded the published `mtp.safetensors`;
    the fold of `hidden_out` into 200058 output rows is untimed; Cpu
    placement beside a GPU body and the half-float hold are unrun. The
    main cache has no truncation, only a start-over, so rejected drafts
    cannot be dropped yet. A malformed `mtp_config` refuses the checkpoint
    even with drafting off, where vLLM checks only when drafting is
    configured. A block past the head's 1,048,576 positions is refused
    where vLLM clamps. vLLM's bf16 rounding is not reproduced (F27).
- **F29 (2026-12-03).** Drafting in the shared loops, and the Inkling
  body's rewind (D42 to D47). The two are not joined yet.
  - **The step** (`decoder/drafting.rs`). After a loop commits a token the
    reader gives it the next scores row: the row already read if the
    queued draft equals the token, else the drafts ahead are dropped, the
    state is rewound to the committed length and the token is read with
    fresh drafts after it, in one call. Every choice stays in the loop, so
    under exact match a drafted run commits what an undrafted run does.
  - **`Body`** gains `draft` (D42), `drafts()` and `read_rows`, a scores
    row for every position read; the default reads one token at a time,
    the llama body reads once.
  - **The rule.** `Acceptance` is off, exact or rejection; the provider's
    default is exact and a request field overrides it (D46). A body that
    cannot draft runs the default as off and refuses a request that names
    a rule. The checkpoint names the rule that ran; off and exact resume
    each other, rejection only itself (D44); a constrained or greedy run
    under rejection runs and records exact (D45).
  - **Tested on scripted drafters**, on a test body and the llama body,
    rerun here in the 225 library tests: always right, always wrong, right
    for two; greedy and seeded; with a grammar and forced tokens; a pause
    at every boundary; an end token, a stop string and the token limit
    inside an accepted run; a non-finite row at each position. Commits,
    tokens, draw counts and checkpoints equal the undrafted run's. Nine
    tokens take 9 reads undrafted and 2 with drafts that are right.
    Accepting drafts unchecked fails four of the tests.
  - **Rejection sampling** has its rule built and checked (200,000 trials
    on each of four draft distributions, committed probabilities within
    0.006 of the main model's) but is not in the loop: a sampled,
    unconstrained run under it is refused until D48 and D49 are built.
  - **Rewind** (`inkling/model/rewind.rs`, D51). Sliding keys and values,
    the four convolution tails in each of 48 slots, the head's local
    layers and its Markov context each keep `rewind_depth` spare rows, and
    a rewind within that depth cuts rows off. Rerun here, 8 tests: reading
    8 tokens then rewinding to each shorter length agrees with never
    having read them within 2.0e-6, the difference coming from reading the
    kept tokens in a batch of 8 against a batch of k; a cut after an
    identical history is bit-equal. Further back, or 0, starts over.
    The memory, 1.56 MiB a row, is worked out from the config.
  - `InklingModel::draft_with` hands each position's row to a chooser and
    chains on what it returns.
  - **Not done:** the Inkling body does not implement `Body::draft`,
    `drafts` or `read_rows` yet. distillery's journal has no marker (D50).
    The session provider's resume (`infer/prompt.rs`) drops a request's
    rule. Two probe crates in `crates/distillery/probe` are not compiled
    against the new request field. A multi-row read against single reads
    on the published model is unmeasured.
- **F30 (2026-12-04).** What exists for splitting a model, and what the
  Inkling body needs from it. Read from the code, not run.
  - **The stage path is the llama body's.** `decoder/stage.rs` cuts a
    `DecoderModel` at any layer (`LayerRange`, `DecoderStage`,
    `assign_ranges` by memory budget); `StageExecutor::forward` takes one
    `[1, seq, hidden]` tensor and a start position and returns one. The
    wire is two u64 sizes and f32 values with no version byte, under the
    name `mere/inference-stage/v1`. The last stage returns the last row's
    scores only, so a staged body reads one token at a time, rewinds only
    to zero and does not draft.
  - **distillery** (`src/inference_stage.rs` and its directory) serves a
    stage on a peer's endpoint, leases stages through the mesh job board,
    plans ranges by capacity, and falls back to local streaming when an
    owner reclaims. Its tests run two or three endpoints in one process
    over QUIC, on a 2-layer model on the CPU; one ignored test runs
    SmolLM2 on one GPU. No test uses two machines. The hosts' courier for
    delivering inputs is `NoCourier` in every config.
  - **What flows forward in the Inkling body** (`inkling/model.rs` 260 to
    305): the hidden rows, the list of saved inputs, one per block of 6
    layers, which every later layer and the output mix read, and in the
    loop the state at layer 6 and the previous pass's saved states. A cut
    before layer 6 or 18 sends the rows and the saved list once a read; a
    cut inside the loop would cross on all three passes. The 48 cache
    slots, the convolution tails and the paged experts stay with the layer
    that owns them. The draft head reads the running state before visits
    5, 23 and 41 and the final-norm output, which a remote stage must
    send back.
  - **Sizes.** The experts are 93% of the weights and even across layers:
    about 4.9 GB for layers 0 to 5, 9.8 GB for 6 to 17, 4.9 GB for 18 to
    23. One read token carries 2304 f32 values per tensor on the wire.
  - **The fleet, surveyed over SSH:** Q-PC 32 GB, 16 cores, a discrete
    Radeon Vega 56, 228 GB free; iMac-M4 16 GB, 10 cores, 1.2 TB free;
    T-PC 14 GB, 8 cores, 340 GB free; Y-PC 7 GB; S-PC 5 GB; R-PC and X-PC
    did not answer. Q-PC, the M4 and S-PC have a distillery checkout.
  - **Not known:** whether esp's Inkling body builds or runs on macOS;
    what the courier does with a 19.5 GB blob; whether Burn's packed
    tensors work on Metal.
- **F31 (2026-12-04).** The courier and the host, read from the code and
  from murm's transport, not run (D57).
  - **The courier** (`src/mesh_host/courier.rs`) fetches a blob by BLAKE3
    digest from the job's poster, then each attested device, after the
    grant and before the job is prepared. iroh-blobs 0.103.1 verifies as
    bytes arrive and, with a store on disk, asks only for missing ranges,
    so an interrupted fetch resumes. Failures are swallowed and the job
    later fails on a missing blob. There is no progress, timeout, retry
    or record of a delivery; the lease heartbeat says fetching.
  - **Everything around it holds a blob in memory.** The test for a blob
    already held reads it whole and copies it (`courier.rs` 179 to 200);
    the job's namespace reads inputs as byte vectors and hashes them
    again; murm's wrapper stores from bytes and has no import or export
    by path. The one delivery test moves 31 bytes between two hosts in
    one process; nothing in either repository moves more than 1 MiB.
  - **How a stage worker gets weights today.** A stage job carries a
    library row id, not weights. The worker resolves the row in its own
    layer library (`esp::infer::layer_library`, schemas
    `esp.layer-weights/v1` and `esp.expert-weights/v1`: content-addressed
    pieces for each layer and each expert) and must already hold it. The
    Inkling reader opens a directory and seeks in one file; nothing joins
    it to the library.
  - **No program runs a host.** The resident code binds a transport and
    mounts a stage service as a library; the tests build hosts in
    process. distillery turns on neither mDNS nor a relay, though the
    transport offers both.
  - **To build for D57 and D60 to D62:** the Inkling import into the layer
    library and an expert source over it; a held test that does not read
    the blob; courier progress, timeout and a delivery record; a list of
    a stage's pieces as job inputs; the host binary and its settings.
- **F32 (2026-12-04).** Upstream Burn on packed tensors and Metal, for
  D58. A lane's reading of tracel-ai/burn, cubecl and cubek at the pre.3
  tags and on main (burn `3076eeb`), not checked here and not run.
  - **Which shader path runs decides it.** cubecl's wgpu runtime compiles
    to SPIR-V on Vulkan with burn-wgpu's `vulkan` feature, to native Metal
    shaders with `wgpu-msl`, and to WGSL otherwise. WGSL has no 8-bit
    type: it registers the FP8 scale types for conversion only, so
    `supports_dtype` is false there, and burn #5794 skips scalar UE4M3
    scale tests on it. The Metal shader path registers them with buffers.
    Burn's own test asserts `supports_dtype` true for NVFP4 as
    `PackedU32` only under `vulkan` or under `wgpu-msl` on Apple.
  - **F16's false answer** on the laptop is likely the WGSL path (the
    `vulkan` feature off) or a device without 8-bit storage; which was
    not checked. The multiply that works there may be the decoded
    fallback (`tune/floor.rs`), which decodes packed inputs first.
  - **The panics.** `PackedNative` and `Native` with 4-bit values reach
    `panic!("Can't store native sub-byte values")` in
    `burn-backend/src/cubecl.rs`, still on main.
  - **Open upstream reports that touch this:** cubek #515 (intermittent
    dropped terms in the quantized multiply on Metal, an M2 Pro), cubek
    #1309 (wrong results for a transposed block-quantized right side),
    cubek #985. Burn #6642, in pre.3, reads FP8 tensors as stored and
    was tested on Metal.
  - **For the M4:** build with `wgpu-msl`; NVFP4 and MXFP8 as `PackedU32`
    is the path upstream claims; #515 and #1309 are the risks to watch
    in the comparison. pre.3 is the newest release.
- **F33 (2026-12-04).** P5 closed: the draft head joined to the body,
  rejection sampling, and what drafting buys on the laptop.
  - **The body drafts through the shared step.** `InklingModel` implements
    `Body::drafts`, `draft` and `read_rows` (`inkling/model/drafting.rs`).
    On the small model, with the head on, the provider and the plain loop
    commit the tokens they commit with it off at every pause boundary,
    greedy and seeded, with an image prompt too (`inkling_tiny_drafting`,
    6 tests). `read_rows` is within 2.35e-6 of reading one token at a
    time. A scripted drafter over the real rewind takes 4 reads for 30
    tokens when always right and 29 when always wrong.
  - **The published head matches the transcription.** All 28 drafts over
    four prompts equal the PyTorch copy's. Largest differences on the CPU:
    captured states 1.4e-5, base logits 3.2e-5, final logits 2.2e-5; with
    the body on the GPU the final logits are 1.13e-3 apart against a
    smallest reference margin of 1.8e-1 (`inkling_draft_scores`).
  - **Rejection sampling** runs in the shared step in the plain, async and
    durable loops with separate streams per step (D48), and a resumed run
    redoes the step from its recorded start (D49). The journal carries a
    list of markers (D50); one marker is written as a plain string so
    older readers still read it. The bonus token after a full acceptance
    uses the step's redraw stream, a lane's reading of D48. 21 rejection
    and drafting tests among 232 lib tests.
  - **What it buys here** (`inkling_draft_measure`, RTX 4060 Laptop, 3 GiB
    of experts, greedy, two chat prompts; `p5_measure.txt`). Tokens equal
    the undrafted run in every row.

    | head | prompt | new tokens | tokens/s | reads | accepted of proposed | draft s |
    |---|---|---|---|---|---|---|
    | off | planet | 65 | 0.312 | 65 | | |
    | CPU | planet | 65 | 0.210 | 20 | 45 of 140 | 96.3 |
    | GPU | planet | 65 | 0.363 | 20 | 45 of 140 | 18.7 |
    | off | gears | 96 | 0.395 | 95 | | |
    | CPU | gears | 96 | 0.185 | 48 | 47 of 336 | 194.6 |
    | GPU | gears | 96 | 0.249 | 48 | 47 of 336 | 40.3 |

    The head on the CPU is slower in both. On the GPU it is 16% faster on
    the short answer and 37% slower on the longer one. A read of 8 rows
    costs about 6.6 s against about 2.4 s for one, so a draft pays only
    when about 3 of its 7 tokens are kept; the short answer kept 2.25 a
    draft, the longer one 0.98, with 24 of 48 drafts keeping none. Peak
    VRAM is about 7.6 GB in every row, at the card's limit, and the off
    run started with 2.4 GB already in use by desktop programs against
    about 1 GB for the others, so its speed is the least certain.
  - **F28's doubt** stays open: acceptance is low on the longer answer,
    and nothing here can tell a weak head from a misread port, since both
    readings came from vLLM's code.
  - Drafting stays off by default (D41). Past the head's position limit
    the body drafts nothing and the run goes on (D64).
- **F34 (2026-12-04).** P6 as built on one machine, after D71's cut.
  - **Stage protocol v2** (`decoder/stage/wire.rs`): one frame, a named
    list of f32 tensors, refusing non-finite values, unknown names and
    oversized frames. Llama stages use it; ALPN `mere/inference-stage/v2`.
  - **Inkling stages** (`inkling/stage.rs`, `model/stack.rs`,
    `model/staged.rs`): cuts at layers 6 and 18 only. On the small model
    the splits 0..6|6..24, 0..18|18..24 and 0..6|6..18|18..24 equal the
    whole body on all rows and on all 48 drafts; rewind is exact; tokens
    through the provider are equal, greedy and seeded
    (`inkling_tiny_stages`, 6 tests). The output head and draft head stay
    on the coordinator (D69); a failed staged rewind restarts the run
    (D70; the placement record for it is not written yet).
  - **Two endpoints on one machine** chain layers 0..6 and 6..24 through
    distillery's stage service and commit the whole body's tokens. A flaky
    failure there was the client dropping each stream without reading its
    end, so the service's close sometimes saw a stop before the
    acknowledgement; `read_reply` now reads to the end. The older
    idle-stage test raced its own 1 s timeout against stage loading and
    now uses 3 s; the stage file passed 8 runs in a row.
  - **Pieces** (`inkling/pieces.rs`, `library.rs`): the checkpoint imports
    as 3,101 pieces, 20,163,766,520 bytes; a model loaded from them is
    bit-equal to one loaded from the directory. Stage 0..6 needs
    4,694,000,424 bytes, 6..18 7,592,455,752, 18..24 6,604,945,480; the
    vision tower 636,563,480 and the draft head 635,801,384. The piece
    list is a JSON file beside the library, not a row (D67 withdrawn),
    and the redb library takes 32.1 GB for those pieces.
  - **Courier and host** (`mesh_host/`): the held check asks the store;
    fetches have a timeout and retries from settings; deliveries are Step
    records; pieces can ride as job inputs; `distillery-host` starts a
    host from a TOML file with a seed-file identity, listed peers and
    mDNS. A 160 MiB file crossed between two hosts and resumed. mDNS is
    untested between two machines, and a listed address goes stale when a
    host restarts (D66 withdrawn).
  - **Not built:** the stage service loading from library pieces, the
    host binary mounting a stage service, and the two-machine run.
- **F35 (2026-12-04).** P6 after D72, still on one machine.
  - **The piece list is a record in the library** (`inkling/library.rs`,
    `stored_pieces`), carrying the model's config so a device needs only
    the library; `pieces.json` is gone. A library holds one Inkling piece
    list. The published 30 GB library predates this and has no record;
    re-importing writes one.
  - **A stage loads from a library** (`inkling_library_stage_factory`):
    it refuses a row that is not the library's piece list and any piece
    it needs that is absent. With each stage given a library holding only
    its own pieces, layers 0..6 and 6..24 over two endpoints commit the
    unstaged run's tokens, greedy and seeded.
  - **A failed staged rewind is recorded** in the chain's own record
    (`StageTraffic::restarts`), not the checkpoint's placements, which
    the chain cannot reach: they are built inside esp's provider. Its
    `at_token` counts the prompt.
  - **A fixed port** (`port` beside `bind` in the host's settings, murm
    `0d9dd7d`): a host restarted on it keeps its address and a peer
    listing that address fetches from it again.
  - The port lane's own repeats of the stage tests on the new transport
    passed 6 of 10 on wall-clock timeouts while other builds loaded the
    machine; later runs here passed 4, 5 and 3 in a row. Blob delivery
    took 200 to 284 attempts there against 53 on the old transport;
    whether the transport or the load explains it is not established.
  - **Still not built:** a coordinator that makes a staged Inkling model
    and its tokenizer into a provider, the host binary mounting a stage
    service, and the two-machine run.
- **F36 (2026-12-23).** The published model across two machines, by a
  test harness and not by `distillery-host`. Built from `a9661a7` with its
  recorded lock (Burn 0.23.0-pre.3), release profile, everything on CPUs.
  - **What ran.** T-PC held the coordinator, the output head and layers
    0..18; the M4 held layers 18..24. Leases, admission and stage traffic
    went through the mesh and iroh between them. The checkpoint was copied
    to both by scp with equal SHA-256, not by the courier (D57), and each
    stage read it from its directory. The harness and logs are in
    `Code/testing/distillery/inkling-2026-12-23`; it is not in the tree.
  - **Tokens.** The small model's 24 greedy tokens equal the unsplit
    body's. On the published model the five-token prompt's 8 greedy tokens
    equal the reference's: first token at 60.1 s, 232.6 s in all, 553,976
    payload bytes each way, peak RSS 9.0 GB on T-PC and 2.3 GB on the M4.
  - **The 24-token prompt failed:** "stage call timed out", at the 60 s
    call timeout the harness set. The harness could not set more:
    `StageService::mount` passes `call_timeout` to murm as the wait for a
    connection's first stream, and murm refuses more than 60 s
    (`bounded_accept.rs`). The same setting also bounds the whole served
    call and closes a stage that has been idle that long, so a slow lower
    stage can cost the upper one its lease. Whether separating the three
    is enough for this prompt has not been run.
  - **The M4 alone.** The esp and distillery Inkling tests on the small
    model pass there, the text decoder's on Metal too. The published model
    on its CPU gives the reference's 8 tokens on both prompts, about 11 s
    and 9 s a token after the first, peak RSS 4.8 GB with half-precision
    ordinary weights and 2 GiB of experts. With f32 weights and 5 GiB the
    machine swapped until SSH stopped answering, so a stage there needs a
    memory setting. The split was slower than the M4 alone.
  - **Not run:** the published model on the laptop's GPU (other builds
    held the laptop), and on the M4's GPU (D58's best effort).
  - **P6 still needs** what F35 lists, unchanged in the code: the host
    binary mounting a stage service, and a coordinator that makes a staged
    Inkling model and its tokenizer into a provider. Then the call-timeout
    split above, the pieces delivered by the courier between two machines,
    and D59's result file from that run.

- **F37 (2026-12-23).** The stage call limit is a setting, and the prompt
  that hit it now finishes.
  - **The fix (`5f0ff24`).** `StageService::mount` caps the first-stream
    wait it gives murm at 60 s and keeps `call_timeout` for the served
    call, so `call_timeout_ms` can go up to the lease limit of 24 hours.
    Left out of a settings file, it reads as 300,000 ms. A stage idle for
    `call_timeout` still closes; D71 withdrew a separate setting for that.
    Graphshell's resident sets 60,000 ms itself and was not changed.
  - **The rerun.** F36's harness, machines and cut, built from `a801f0d`
    with the fix, a 300 s call timeout and half-precision ordinary
    weights. The 24-token prompt's 8 greedy tokens equal the reference's:
    first token at 170.4 s, 445.4 s in all, 1,429,496 payload bytes each
    way, peak RSS 5.1 GiB on T-PC (1 GiB of experts a stage) and 2.0 GiB on
    the M4 (2 GiB). Both machines also had other builds running, so the
    times are not a clean measurement. The split is still slower than the
    M4 alone (F36).
  - **A run before it** gave T-PC's stages 2 GiB of experts each and made
    six tokens; then the kernel killed the coordinator for memory, beside
    a Rust build. Nothing in Distillery checks a stage's memory settings
    against what the machine has free.
  - **On a Mac** the `inference_stages` tests need a higher open-file limit
    than the default 256: four failed there, and all eight passed after
    `ulimit -n 4096`.

## Progress

- **2026-11-20:** plan written from the model's config, tensor index and
  card, the tree at `0e2c7ff`, and Mark's answers. No code changed.
- **2026-11-20:** D5–D8 recorded. D6 reopened as fork 1 by F6.
- **2026-11-20:** D9 recorded; P1g added for the GGUF reader.
- **2026-11-28:** F7 added from a probe run on this machine; fork 1 restated. An earlier reading that Burn could not execute NVFP4 at all, and a later one that it needed no decoding, were both wrong for this GPU.
- **2026-11-29:** D10 to D12 recorded; the GGUF reader built and measured on two published Qwen3 files (F8).
- **2026-11-30:** F9 added: both files run as Q4Block32 on the GPU beside the original's own import; P1g's done-condition met for Qwen3.
- **2026-12-02:** fork 1 measured on Inkling's experts; pre.3 runs the stored formats on the GPU (F16). Ruled as stored (D18).
- **2026-12-02:** P2 done: the published checkpoint on the CPU matches the reference on four prompts (F15).
- **2026-12-02:** P2's first half: the text decoder on the CPU matches the reference on a small model (F14).
- **2026-12-02:** P1 built and measured on the published checkpoint (F13).
- **2026-12-02:** the checkpoint fetched and its header read (F12); D15 to D17 recorded.
- **2026-12-02:** P0 done for the text decoder (F11); fork 3 opened for the prediction head's reference.
- **2026-12-02:** D13 and D14 recorded; fork 1 restated with a Q8Block32 candidate and moved to P3; fork 2 closed (F10).
- **2026-12-02:** F9 extended with the Q8Block32 run and a correction: Q8Block32 does run on the laptop GPU.
- **2026-12-02:** the body runs on the laptop GPU inside 8 GB and matches the reference on the published checkpoint (F17, F18; D19, D20). A token takes about 7 s, not yet explained.
- **2026-12-02:** a GPU token profiled: two thirds of it is building experts that are not held (F19). D21 recorded.
- **2026-12-02:** experts written in Burn's bytes with a host tier (D22, F20): a GPU token is about 2 s.
- **2026-12-03:** P3 done: the body is a provider with the checkpoint's own chat template, a streamed identity, durable generation and a GPU decision that replays (F21, D23).
- **2026-12-03:** P4 assessed (F22); D24 to D31 recorded.
- **2026-12-03:** the vision encoder matches the reference on the small model (F23).
- **2026-12-03:** image-and-text prompts on the published checkpoint match the reference on the CPU and the GPU (F24); the provider's image path is still to build.
- **2026-12-03:** D32 to D35 recorded for the provider's image path.
- **2026-12-03:** images go through the provider and the decision driver, and a GPU decision about an image replays only with that image (F25; D36, D37).
- **2026-12-03:** P4 done: a journaled image run resumes with the caller's images (F26).
- **2026-12-03:** P5 opened: the prediction head is a speculative-decoding drafter, implemented in vLLM (F27); fork 3 closed (D38), D39 to D41 recorded.
- **2026-12-03:** the prediction head's forward pass matches a separate PyTorch transcription on the small model (F28); the generation loop that uses it is still to build.
- **2026-12-03:** D42 to D47 recorded for the drafting loop.
- **2026-12-03:** exact-match drafting runs in every loop on scripted drafters and the Inkling body rewinds (F29); D48 to D51 recorded.
- **2026-12-04:** P6 opened: the stage path and the fleet surveyed (F30); D52 to D59 recorded.
- **2026-12-04:** the courier and host read (F31); D60 to D62 recorded.
- **2026-12-04:** P5 done: the published head matches the transcription, drafting and rejection sampling run in every loop with equal tokens, and the laptop measurement shows no reliable gain (F33); D63, D64 recorded. P6 assessed (F30 to F32) and ruled (D52 to D62).
- **2026-12-04:** P6 on one machine: stage protocol v2, Inkling stages, piece import, courier fixes and the host binary (F34); D65 to D70 recorded, then D71 cut P6 back to the two-device run.
- **2026-12-04:** D72 restores the bind port and the piece record; stages load from library pieces, restarts are recorded, the host takes a fixed port (F35).
- **2026-12-23:** a harness runs the published model across T-PC and the M4 with the reference's tokens on a short prompt; a longer one hits the 60 s stage call limit (F36). P6 stays open.
- **2026-12-23:** the stage call limit is a setting, five minutes by default, and the longer prompt matches the reference across both machines (F37). The rest of P6 is on hold (D73).

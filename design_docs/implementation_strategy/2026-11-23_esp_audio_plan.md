# ESP audio plan

**Date:** 2026-11-23
**Status (2026-12-23):** in progress. A1 landed 2026-11-23 on CPU fixtures; its
real-model parity on a GPU was measured in f32 and in f16 on 2026-12-08 (A1's
open item 1, closed; F22). Step 0, the shared groundwork, landed 2026-12-08
and carries A1's open item 3. A1's open items 2 and 4 remain open. A2, the
Parakeet port, landed 2026-12-23 and matches PyTorch on both checkpoints
on the CPU (F23); its run on a real GPU is open (F29). A3 is open, under decisions D1, D3 and D4.
**Source:** `mere/design_docs/2026-11-22_burn_ecosystem_survey_brief.md`, §8.
Mark ruled there that ESP gets an `audio` namespace beside `infer` and `embed`
(later `image` and `label` too), that third-party weights are fetched by the
person and never bundled, and the lift order below.

## Rules carried from the brief

- Port on the plain-Burn path. Watershed's CubeCL kernels and hand-tuned matmul
  table stay out until the plain path is measured on the family's machines.
- Harvest bunsen by kit; do not depend on it.
- ESP takes the caller's `Device` and bundles no checkpoints. A row records the
  checkpoint's origin, hash and license, or that it declares none.

## Decisions

Mark answered four questions on 2026-12-08, after the sources of A2 and A3 and
the Woodshed consumer had been mapped (see Findings for the maps). Each entry
quotes his answer. The options listed are the ones the maps record:
`htdemucs_map.md` section 10, `parakeet_map.md` section 12 and
`catalog_and_consumers.md` section 6, each with its Corrections. The keys are
`esp-audio D1` to `esp-audio D4`.

- **D1. HTDemucs as a child module, with a shared trait and loader now (Mark,
  2026-12-08):**
  asked where the two ports live in `esp::audio`, and whether separation gets
  a shared contract before its second backend exists: "Child module plus trait
  now". Options on record for HTDemucs: a child module `separation::htdemucs`
  with its own features; a sibling `audio::htdemucs` after the shared types
  are lifted into `esp::audio`; the same module and the same
  `audio-separation` feature, with prefixed type names; or peers
  `separation::roformer` and `separation::htdemucs`. For the contract: a trait
  and a loader in `esp::audio::separation`; unrelated concrete types that
  Woodshed unifies; or a closed enum of the two models. For Parakeet:
  `audio::transcription` or `audio::parakeet`.

  What it settles: Parakeet lives in `esp::audio::transcription`, behind the
  features `audio-transcription` and `audio-transcription-wgpu`. HTDemucs
  lives in `esp::audio::separation::htdemucs`, a child module behind
  `audio-htdemucs` and `audio-htdemucs-wgpu`. A separation trait and a loader
  are added before the ports start, so that a host picks a backend without
  special cases; `BsRoformer` implements the trait first and HTDemucs
  implements it in A3. Every existing public path stays as it is (F9). The
  trait is not named `Separator`: that is already Woodshed's public struct
  `audio_stems::Separator` and Watershed's trait
  (`catalog_and_consumers.md`, K4). It is designed from esp's own needs and
  is not a copy of Watershed's.

  Links: summary Parakeet is `esp::audio::transcription`; HTDemucs is the child module `esp::audio::separation::htdemucs`; a separation trait and loader land before the ports; existing public paths do not change.

- **D2. A2 is offline timed words, with NVIDIA's q8_0 GGUF as a second
  checkpoint (Mark, 2026-12-08):**
  asked how far A2 goes and which checkpoints it reads: "Also NVIDIA's 714 MB
  GGUF". Options on record for the scope: transcription of a whole buffer
  offline, or also bunsen's stream driver. For the checkpoints: NVIDIA's f32
  `model.safetensors` alone; the third-party Phonon-2 archive as well, or
  alone; or NVIDIA's own `parakeet-tdt-0.6b-v3.q8_0.gguf` beside the
  safetensors (F4). For a word's end: upstream's one-shot rule, under which an
  end can pass the next word's start, or ends clipped.

  What it settles: A2 transcribes a whole buffer offline and returns timed
  words in seconds, each word's end clipped to the next word's start and to
  the end of the audio. It has two checkpoint rows:
  `nvidia/parakeet-tdt-0.6b-v3` `model.safetensors`, and NVIDIA's
  `parakeet-tdt-0.6b-v3.q8_0.gguf` from the same repository revision. There
  is no stream driver and no Phonon-2.

  Links: summary A2 is offline whole-buffer transcription to timed words in seconds with clipped word ends; rows for NVIDIA's safetensors and its q8_0 GGUF at one revision; no stream driver, no Phonon-2.

- **D3. The author's HTDemucs files, and one four-stem row (Mark,
  2026-12-08):**
  asked which HTDemucs weights esp names and which variants get a row, given
  what their author says about their license (F3): "Author's files, four-stem
  row". Options on record for the source: the author's own safetensors under
  `adefossez/HTDemucs`, pinned by commit; Meta's `.th` originals; or the
  third-party mirror demucs-rs fetches from. For the variants: rows for the
  four-stem, fine-tuned and six-stem models; the four-stem row alone; or no
  row.

  What it settles: one row, `adefossez/HTDemucs` `955717e8.safetensors`,
  pinned by commit and SHA-256, with its license recorded as none declared
  and the author's statement quoted. The code supports the six-stem and
  fine-tuned shapes and tests them with tiny random-weight models; their rows
  wait.

  Links: summary One HTDemucs row: the author's `955717e8.safetensors`, pinned by commit and SHA-256, license none declared with his statement quoted; six-stem and fine-tuned shapes are supported in code and have no row yet.

- **D4. An MPL-2.0 header and a NOTICE for files ported from demucs-rs (Mark,
  2026-12-08):**
  asked what form files ported from Apache-2.0 code take, when the upstream
  names no copyright holder (F5): "MPL header plus NOTICE". Options on
  record: `MPL-2.0` on the ported files with the Apache-2.0 text in the
  module's NOTICE, as A1 does for MIT; `MPL-2.0 AND Apache-2.0` on those
  files; or the files left under Apache-2.0 alone, with the crate's license
  expression changed to match.

  What it settles: a file ported from demucs-rs carries an MPL-2.0 header
  that names demucs-rs (URL, commit, Apache-2.0) and states that the file was
  changed. The module's `NOTICE.md` carries the Apache-2.0 text, Meta's MIT
  notice for Demucs and the credit to demucs.cpp. Distillery also gains the
  `LICENSES.md` it lacks.

  Links: summary Files ported from demucs-rs take an MPL-2.0 header naming the source and stating the change; NOTICE.md carries the Apache-2.0 text, Meta's MIT notice and the demucs.cpp credit; Distillery gains LICENSES.md.

## A1. BS-RoFormer separation (`esp::audio::separation`)

Landed: Watershed's `crates/roformer` at `1046832`, with its STFT and chunked
overlap-add, behind the `audio-separation` feature (`audio-separation-wgpu`
adds the wgpu backend). Its kernel module is replaced by `plain.rs`, which keeps
the names the layers call and declines every accelerated path, so the layers
take the fallback Watershed already tested. The `MAX_SCORES` attention slicing
stays. Ported from Burn 0.22.1 to this workspace's 0.23.0-pre.2; the only API
change met was safetensors 0.4's `serialize_to_file`. Provenance and the MIT
notices are in `crates/esp/src/audio/separation/NOTICE.md`.

Corrected 2026-12-08: the paragraph above describes the port as it landed and
stays as written. Since then the workspace moved to Burn `=0.23.0-pre.3`
(`6a77e3a`, 2026-11-30; F1) and esp to safetensors 0.8 (`30debc5`, 2026-11-27;
F2), which undid the one API change the port had met.

Evidence, 2026-11-23, `esp-audio` build lane: `separation_parity` passes 7
CPU cases on `Device::flex()` (tiny random-weight model against PyTorch per
layer, STFT, one chunk, whole songs against `demix`, cancellation, f16 on quiet
input, converted weights bit-exact). The library's 17 `audio` unit tests pass.
Clippy with `audio-separation-wgpu` is clean for the new files; the default
`esp` build is unchanged.

Open (items 1 and 3 closed 2026-12-08):

1. Done 2026-12-08 (F22). Real-model parity on a GPU, with the checkpoint, its
   `.yaml` and a PyTorch chunk dump in `ESP_ROFORMER_DIR`:
   `real_model_matches_pytorch` compares the layers, the masks and the chunk's
   final audio in f32, and `real_model_in_half_stays_near_pytorch` the masks
   and the audio in `Precision::Half`.
2. Timing and memory on the family's machines, as the baseline for deciding
   whether Watershed's kernels come back.
3. Done 2026-12-08 (step 0). The row for BS-RoFormer SW is in
   `crates/esp/src/audio/models.json`: the commit-pinned URL, size and SHA-256
   of the checkpoint and of its config, and the license recorded as not
   declared (F18, F19).
4. Started with [stems from a recorded Hocket layer](https://github.com/merely-made/woodshed/blob/main/design_docs/2026-12-04_hocket_stems_plan.md).
   Whole-song import as stereo tracks (brief §8) remains open.

## Step 0. Shared groundwork for A2 and A3

One change that lands before the two ports start. It holds what both need, so
that afterwards the ports work in separate files of one checkout, and it holds
no Parakeet or HTDemucs model code. Its parts:

- Shared modules lifted out of `separation`: the weight reader, with a key
  prefix, a listing of tensor names and a caller's rule for what stays f32
  when a checkpoint is converted to half precision; and one cancellation
  type. Transcription must not depend on BS-RoFormer code or on the
  `audio-separation` feature (F10).
- The separation trait and loader of D1, implemented for `BsRoformer`. A
  wrong sample rate is an error there (F11, F21); `BsRoformer::separate`
  keeps its signature for Woodshed (F9).
- Cargo rows for `audio-transcription`, `audio-transcription-wgpu`,
  `audio-htdemucs` and `audio-htdemucs-wgpu`, with stub modules, so that the
  ports rarely touch `crates/esp/Cargo.toml`. A `[[test]]` row lands only
  together with its file (F8).
- The manifest `crates/esp/src/audio/models.json` with the BS-RoFormer SW row
  (A1's open item 3), its embedded constant, and a test of its invariants
  (F18, F19).
- A1's real-model test made complete: the chunk's final audio in f32, the
  model in `Precision::Half` under bounds that are measured and justified
  where they are set (F13, F22), and a length check in the test's error
  helper (F12).
- `LICENSES.md` at the repository root, covering what Distillery holds today,
  the Watershed port included (D4).

Done-conditions:

- Done when: every name Woodshed imports from `esp::audio::separation`
  resolves at its present path with its present behavior (F9), and
  `separation_parity` passes its existing cases.
- Done when: esp builds, and Clippy and the tests pass, with each audio
  feature alone, run by hand through the build wrapper (F6);
  `audio-transcription` builds without `audio-separation`.
- Done when: the manifest test passes on the BS-RoFormer SW row.
- Done when: the real-model test passes on the fetched checkpoint in f32,
  final audio included, and in `Precision::Half`; the measured bounds are
  recorded here.
- State (2026-12-08): landed. The measured bounds are in F22.

## A2. Parakeet TDT from bunsen

Timed words (`start`, `end` in seconds) for `timed-text`. bunsen is already on
the device API, so the port is about its weight readers and Rekey, not
signatures.

Scope, 2026-12-08 (D1, D2): `esp::audio::transcription`, behind
`audio-transcription` (`audio-transcription-wgpu` adds the wgpu backend). It
transcribes a whole buffer offline. It has no stream driver and no Phonon-2
reader.

- Done when: a whole buffer comes back as words with `start` and `end` in
  seconds, and no word ends after the next word starts or after the audio
  ends (D2).
- Done when: a random-weight model is checked against a PyTorch reference,
  and each of the two checkpoints of D2 loads and transcribes in a test the
  person runs on the fetched file. What each test compares, and its measured
  tolerance, are recorded here when the test lands.
- Done when: the manifest has a row for `model.safetensors` and a row for
  `parakeet-tdt-0.6b-v3.q8_0.gguf`, both at the revision in F4, each with its
  size, SHA-256 and license.
- Done when: esp builds, and Clippy and the tests pass, with
  `audio-transcription` alone (F6).
- Needs: step 0.
- State (2026-12-23): landed. What the tests compare, and the measured
  tolerances, are in F23. Every limit is on the relative RMS error.
  - `transcription_parity`, random weights, on every run: the features and
    every layer against transformers in f64 (limits 1e-4 and 1e-5), and the
    decoded tokens, frames and durations exactly.
  - `real_model_matches_transformers` and
    `quantized_model_matches_transformers`, run by hand on the fetched files:
    the features, every encoder layer and the projected output (limit 1e-4),
    then the tokens, frames, durations and text exactly.

## A3. HTDemucs from demucs-rs

The CPU-capable fallback. Needs the move from `B: Backend` to the device API,
from Burn 0.20.1, and the parity fixtures demucs-rs lacks.

Scope, 2026-12-08 (D1, D3, D4): `esp::audio::separation::htdemucs`, a child
module behind `audio-htdemucs` (`audio-htdemucs-wgpu` adds the wgpu backend),
implementing the separation trait of step 0. The code covers the four-stem,
six-stem and fine-tuned shapes; only the four-stem checkpoint gets a row.

- Done when: tiny random-weight models of the four-stem, six-stem and
  fine-tuned shapes are checked against PyTorch Demucs, with fixtures made
  for this port (D3). What each test compares, and its measured tolerance,
  are recorded here when the test lands.
- Done when: the author's `955717e8.safetensors` (F3) loads and is checked
  against PyTorch Demucs in a test the person runs on the fetched file.
- Done when: a host loads the model through the loader of step 0 and
  separates on the CPU backend, and audio at a rate other than the
  checkpoint's is refused with an error (F21).
- Done when: the manifest has the one row of D3.
- Done when: every file ported from demucs-rs carries the header of D4, and
  the module's `NOTICE.md` carries the Apache-2.0 text, Meta's MIT notice and
  the demucs.cpp credit.
- Needs: step 0.
- State (2026-12-08): in progress.

## Findings

"The maps" are four read-only source maps written on 2026-12-08 and kept in
`Code/output/esp-audio/maps/`: `esp_conventions.md`, `parakeet_map.md`,
`htdemucs_map.md` and `catalog_and_consumers.md`. Each ends with a Corrections
section from an independent second reading, which holds wherever it differs
from the body. They read distillery at `e75a748`, Woodshed at `2281f75d`,
Watershed at `1046832`, bunsen at `d6ce5ea2` and demucs-rs at `9f156d0`.
Line references below are at those commits. Nothing was built for the maps.

- **F1 (2026-12-08). Burn moved after A1 landed.** A1 was ported onto
  `=0.23.0-pre.2` (`bf4bb4a`, 2026-11-23). The workspace moved to
  `=0.23.0-pre.3` in `6a77e3a` (2026-11-30), which changed two lines of
  `crates/esp/Cargo.toml` and no audio source; the pin is at
  `crates/esp/Cargo.toml:47-48`. (`esp_conventions.md`, section 0 item 1;
  `catalog_and_consumers.md`, K6.)
- **F2 (2026-12-08). safetensors moved after A1 landed.** A1 landed on
  safetensors 0.4. `30debc5` (2026-11-27) took esp to 0.8
  (`crates/esp/Cargo.toml:81-82`) and undid the one API change the port had
  met: the `serialize_to_file` call at
  `crates/esp/src/audio/separation/weights.rs:211` is Watershed's again.
  (`esp_conventions.md`, section 0 item 2.)
- **F3 (2026-12-08). The HTDemucs weights have no clear license, and their
  author hosts them himself.** The README of the author's fork says in its
  License section that the code is MIT and that "The license of the weights
  is not clear": the training data includes research-only MUSDB material and
  Meta's own data, he cannot grant a license, and he expects non-commercial
  terms for the six-source model, which was trained only on Meta's internal
  data (https://raw.githubusercontent.com/adefossez/demucs/main/README.md,
  section License). The four-stem model was trained on MUSDB HQ plus other
  songs, so it stands on no firmer ground. With release 4.1.0 of the fork he
  hosts the models on Hugging Face as safetensors: `adefossez/HTDemucs` at
  commit
  `cbc8a9b1a87023b7fd74e7b3412e6321c0eab003` holds `955717e8.safetensors`,
  84025440 bytes, SHA-256
  `d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd`. None of
  his three model cards carries a license tag. (`catalog_and_consumers.md`,
  K1; `htdemucs_map.md`, sections 5.3 and 5.4, Corrections 12 and 13.)
- **F4 (2026-12-08). NVIDIA publishes a q8_0 GGUF beside its safetensors.**
  `nvidia/parakeet-tdt-0.6b-v3` at revision
  `541d1f99c6b0c3cd0b11a95167540bb8edefd82b` lists
  `parakeet-tdt-0.6b-v3.q8_0.gguf` (713975456 bytes, SHA-256
  `e3880d0aaaaf2c308ea2c35016b2b895c423eb3fda924c1b463d1c19b7f4d32e`) beside
  `model.safetensors` (2508311120 bytes, SHA-256
  `3a2026366188c8c68598edbbff92f8d11590a08e0ae2e6775544e7b07d6a5e11`), under
  CC-BY-4.0. esp already decodes Q8_0 tensors from GGUF behind its `gguf`
  feature (`crates/esp/src/infer/gguf/blocks.rs:29`).
  (`catalog_and_consumers.md`, section 2.7 and K7; `parakeet_map.md`,
  Corrections C, ruling 2.) Amended 2026-12-08 from the headers of the two
  fetched files, both matching the hashes above: the GGUF is not the
  safetensors re-encoded. It has 701 tensors under NeMo's names
  (`encoder.pre_encode.*`, `preprocessor.fb`), 399 in F32, 272 in Q8_0 and 30
  in F16, with its dimensions in GGUF's reversed order, and it carries the
  mel filterbank, the 8192-token vocabulary and the model's settings as
  `asr.*` keys. The safetensors has 723 tensors under transformers' names
  (`encoder.layers.*`, `encoder_projector.*`), 699 in F32 and 24 in I64 (the
  batch norms' `num_batches_tracked`). The GGUF row therefore needs its own
  name mapping in A2.
- **F5 (2026-12-08). demucs-rs is Apache-2.0 only and names no holder.** At
  `9f156d0` its `LICENSE` is the Apache-2.0 text with the appendix
  placeholder unfilled (`LICENSE:189`; `README.md:237` states the license).
  It has no NOTICE file, no source file that carries a copyright line and no
  `license` field in a `Cargo.toml`. Its history has two authors, Nikhil Unni
  and Seto Elkahfi. It credits Meta's Demucs and demucs.cpp, both MIT, at
  `README.md:231-232` and reproduces neither notice.
  (`esp_conventions.md`, Corrections 6 and 7; `htdemucs_map.md`, section 9.1;
  `catalog_and_consumers.md`, K9.)
- **F6 (2026-12-08). The commit hooks do not compile the audio code.** The
  Clippy hook is `cargo clippy --all-targets` with default features
  (`.pre-commit-config.yaml:24-29`), esp's default feature set is empty
  (`crates/esp/Cargo.toml:161`), and no other manifest in the repository
  names an audio feature. Clippy and the tests for each audio feature are run
  by hand, through the build wrapper, before a landing. (`esp_conventions.md`,
  section 0 item 4.)
- **F7 (2026-12-08). Burn's explicit padding changed arity between
  demucs-rs's Burn and this workspace's.** `PaddingConfig1d::Explicit` went
  from one value to two (left, right), and `PaddingConfig2d::Explicit` from
  two (height, width) to four (top, left, bottom, right)
  (`burn-nn-0.23.0-pre.3/src/padding.rs:31, :61`; 0.20.1 from docs.rs).
  demucs-core has 16 such sites, five of them in model code
  (`demucs-core/src/model/conv.rs:29, :74, :121, :164, :224`). The old forms
  do not compile, but a wrong mapping does: `Explicit(h, w)` becomes
  `Explicit(h, w, h, w)`, not `Explicit(h, h, w, w)`. (`esp_conventions.md`,
  Corrections 3; `htdemucs_map.md`, Corrections 1.)
- **F8 (2026-12-08). A `[[test]]` row without its file breaks every Cargo
  command in the workspace.** Cargo resolves test targets when it loads the
  manifest, whatever features the row requires, so a row added before its
  file stops the other port's builds and the hooks. The map records this as
  known Cargo behavior and did not run it. (`esp_conventions.md`,
  Corrections 11.)
- **F9 (2026-12-08). Woodshed fixes the public shape of
  `esp::audio::separation`.** `woodshed/crates/audio-stems/src/lib.rs:12-13`
  imports `Precision`, `BsRoformer`, `Config`, `Device`, `StereoBuffer` and
  `Weights`, receives `Cancelled` through `separate`'s return type, and reads
  `Config` fields by name. Its test `invalid_model_chunking_is_rejected`
  (`woodshed/crates/audio-stems/src/tests.rs:95-110`) unwraps `Config::from_yaml` on six invalid configs,
  so checks moved into `from_yaml` would fail it. Woodshed takes esp from
  Distillery's main (`woodshed/Cargo.toml:68`); a change reaches it at its
  next resolve. (`catalog_and_consumers.md`, section 4.2 and K3.)
- **F10 (2026-12-08). The weight reader cannot be used from a transcription
  module as it stands.** `Weights` sits in a private module of `separation`
  that is compiled only with `audio-separation`
  (`crates/esp/src/audio/mod.rs:9-10`, `separation/mod.rs:22, :31`), and
  `convert_to_half` calls BS-RoFormer's `stays_f32`
  (`separation/weights.rs:192`). The reader answers `has` and `read` only: it
  cannot list tensor names, which demucs-rs's loader relies on, or strip a
  key prefix, which bunsen's toy Parakeet fixture carries.
  `separation::Cancelled` prints "separation cancelled"
  (`separation/separate.rs:19-21`), so a second module cannot simply share
  it. (`catalog_and_consumers.md`, K5 and K11; `parakeet_map.md`,
  Corrections B2 and B11.)
- **F11 (2026-12-08). `separate` cannot refuse a wrong sample rate.**
  `BsRoformer::separate` returns only `Cancelled` and reads
  `input.sample_rate` only to copy it to the output
  (`separation/separate.rs:19-21, :32`, `separation/chunks.rs:124`). Audio at
  another rate yields wrong stems and no error; Woodshed resamples before it
  calls. (`htdemucs_map.md`, Corrections 16; `catalog_and_consumers.md`,
  section 4.2.)
- **F12 (2026-12-08). The parity test's error helper has no length check.**
  `error` in `crates/esp/tests/separation/reference.rs:37-45` zips the result
  with the reference, so a short result is compared over fewer values against
  the whole reference's energy and scores better, not worse.
  (`esp_conventions.md`, Corrections 14.)
- **F13 (2026-12-08). `audio-separation-wgpu` is not the backend Watershed
  measured.** The feature adds `burn/wgpu`, which gives
  `Device::wgpu(DeviceKind)`: the WGSL path, with no autotune and no fusion.
  Watershed ran `Device::metal` on macOS and `Device::vulkan` elsewhere,
  which need `burn/metal` and `burn/vulkan`
  (`burn-0.23.0-pre.3/Cargo.toml:130-135, :205-211`). The doc comment on
  `Precision::Half` (`separation/model.rs:25-26`) still carries Watershed's
  figures, about 1.6 times faster on Metal and masks within 3e-3 of
  PyTorch's; neither is measured on this backend. (`esp_conventions.md`,
  Corrections 12.) Amended 2026-12-08, with step 0: that text is now in the
  doc comment of `BsRoformer::load`. The mask figure has been measured on
  this backend for all masks together (F22), and the comment gives it so. The
  speed and memory figure is attributed there to Watershed and is still not
  measured on this backend (A1's open item 2).
- **F14 (2026-12-08). The CPU path runs Burn's flex backend without threads
  or SIMD.** In both of Woodshed's lockfiles `burn-flex` resolves without
  `rayon` and without its SIMD dependencies, because esp turns on neither
  `burn/rayon` nor `burn/simd`; the STFT has its own scoped threads. A CPU
  timing for A1's open item 2, or a comparison with HTDemucs, measures that
  configuration unless those features are on. This is read from the
  lockfiles and the feature chain; nothing was built.
  (`catalog_and_consumers.md`, section 1 item 6 and its rechecked claim C14;
  `htdemucs_map.md`, section 3.4.)
- **F15 (2026-12-08). demucs-rs's chunking is not Python's.** It differs from
  `apply_model` in its window, in how the last chunk is padded and in the
  number of chunks, and it leaves the first and last output samples at zero.
  Its single pass for a short song has no counterpart in Python, where a song
  longer than one stride and no longer than one segment is two chunks. Only
  Python's scheme can be checked by a fixture. (`htdemucs_map.md`, section 0
  item 3, section 4.3 and Corrections 7.)
- **F16 (2026-12-08). Three upstream files to be adapted are over the
  600-line ceiling.** `demucs-core/src/lib.rs` is 792 lines,
  `demucs-core/src/weights/load.rs` 798 and bunsen's `front_end.rs` 708;
  `line-ceiling.toml:2` sets 600, checked on every commit, so none lands as
  one file. (`catalog_and_consumers.md`, K10.)
- **F17 (2026-12-08). Whether a third party's random-weight fixture counts as
  weights Mark did not make is not ruled.** A1's two fixtures in
  `crates/esp/tests/fixtures/roformer/` are random-weight models made by
  Watershed's author and are byte-identical to his; bunsen holds a similar
  toy Parakeet fixture with its generator. Regenerating a fixture here avoids
  the question; copying one needs it asked. (`esp_conventions.md`,
  Corrections 4 and 16.)

Choices made in implementation on 2026-12-08. These are not rulings, and each
is open to Mark's correction.

- **F18 (2026-12-08). One manifest file for the audio namespace.**
  `crates/esp/src/audio/models.json`, schema `esp.audio-models/v1`, embedded
  as `esp::audio::AUDIO_MODELS_MANIFEST`. It follows
  `crates/esp/src/embed/meaning_model.json` and
  `esp::embed::MEANING_MODEL_MANIFEST`, which Mark ruled as "One manifest in
  ESP" (F89 in
  `mere/design_docs/archive_docs/2026-10-28/2026-10-02_dynamics_grammar_plan.md`).
  The alternatives on record are one JSON file per model beside its port,
  Eidetic model-library codicils, and a typed table in Rust.
  (`catalog_and_consumers.md`, sections 2.4 and 6, K7.) Open to Mark's
  correction.
- **F19 (2026-12-08). A row with no declared license has `"license": null`
  and a `"license_note"`.** A host that reads the field as an optional string
  then cannot take a sentence for a license identifier, and the note carries
  what was read. The alternatives on record are the string "none declared",
  as A1's open item 3 writes it, "unknown", as Watershed and Hugging Face
  have it, and SPDX's `NONE` or `NOASSERTION`. (`catalog_and_consumers.md`,
  section 2.6 and K7.) Open to Mark's correction.
- **F20 (2026-12-08). HTDemucs chunking follows Python's `apply_model` with
  `shifts = 0`.** Python's scheme is the one a fixture can check (F15).
  Dropping the random shift changes the output against the reference's
  default of `shifts = 1`. (`htdemucs_map.md`, section 10 item 5 and the
  Corrections' note on it.) Open to Mark's correction.
- **F21 (2026-12-08). Separation takes audio at the checkpoint's sample rate,
  and a wrong rate is an error.** The host resamples, as Woodshed does today;
  esp carries no resampler. Through the trait of D1 a wrong rate is refused
  rather than turned into wrong stems (F11). (`htdemucs_map.md`, section 10
  item 6 and Corrections 16.) Open to Mark's correction.

Measured with step 0 on 2026-12-08.

- **F22 (2026-12-08). The real BS-RoFormer SW model matches PyTorch on this
  workspace's wgpu path, in f32 and in f16.** Measured on an Apple M4
  (integrated GPU, Metal) through `Device::wgpu` with `audio-separation-wgpu`
  (F13), against one chunk dumped from PyTorch, and the same to three digits
  in every run. In f32 the 27 traced comparisons are at most 8.8e-6 off
  (limit 1e-3), with all masks together at 8.0e-7; each stem's audio is at
  most 3.33e-6 of the mix and, for the three stems that sound, 5.87e-6 of the
  stem (limit 1e-4). In `Precision::Half` all masks together are 1.20e-3 off
  and one stem's masks at most 6.04e-3 (piano); the audio is at most 5.13e-4
  of the mix and 1.12e-3 of a stem that sounds. The f16 bounds in
  `crates/esp/tests/separation_parity.rs` are 2.5 times each measurement,
  rounded to two digits: 3e-3 for all masks, 1.5e-2 for one stem's masks,
  1.3e-3 of the mix and 2.8e-3 of the stem for audio. The factor is margin;
  no other GPU was measured. Three of the dump's six reference stems (vocals,
  guitar, piano) are 88 to 100 dB under the mix. For those the test shows
  that each output is the right stem and stays near silence: against the
  stem itself the audio is at most 9.44e-5 off in f32 (bound 1e-3) and
  1.10e-2 in f16 (bound 2.8e-2). How those three stems sound in f16 is not
  established by this dump. The runs are in the receipts file,
  `design_docs/archive_docs/receipts/2026-11-23_esp_audio_plan_receipts.md`.

Measured with A2 on 2026-12-23.

- **F23 (2026-12-23). Both Parakeet checkpoints match transformers.** Three
  clips of real speech, 60.0 s of English, 22.2 s of German and 20.0 s of
  French, were compared with transformers 5.27.1 in f32. For the q8_0 file the
  reference ran the same GGUF, unpacked by the `gguf` Python package. On the
  CPU backend no token, frame or duration differs in either checkpoint, the
  features are at most 1.7e-8 off and the worst layer 3.4e-6. Through
  wgpu on software Vulkan (llvmpipe), the q8_0 file matches exactly on the
  French clip. No run on a real GPU has passed (F29). The runs are in the
  receipts file.
- **F24 (2026-12-23). The q8_0 file is close to ties, so the log-mel
  spectrogram is computed in f64.** In the French clip two tokens are 0.02
  apart at one frame. transformers computes its spectrogram in f32, which
  leaves up to 0.013 of error in the top, nearly empty mel band; that is
  enough to turn the rest of the sentence into garbled capitals. With the
  spectrogram in f64, transformers and this port agree. The reference script
  runs transformers' own extractor in f64 for this reason. The f32 checkpoint
  gave the same French text either way.
- **F25 (2026-12-23). The q8_0 file is not a free saving.** Against the f32
  checkpoint it adds one full stop in the German clip and changes nothing in
  the other two. It is widened to f32 when it loads, so it saves download
  size, not memory. Three clips do not establish a word error rate.
- **F26 (2026-12-23). The two files disagree about the vocabulary.** The
  published `tokenizer.json` counts `<blank>` as piece 8192; the GGUF stops at
  8192 pieces. `Parakeet::load` takes either.
- **F27 (2026-12-23). Long audio is cut in quiet places.** A buffer longer
  than `Options::window_seconds` (60 s unless the caller sets it) is
  transcribed window by window, each window starting afresh. On the 60 s
  English clip, windows of 30 s and 20 s changed punctuation, case and one
  spelling, and 30 s added a stray "Yeah."; windows of 10 s lost a repeated
  sentence and misheard a word. One clip was measured.
- **F28 (2026-12-23). A Windows build of the wgpu path with the GNU toolchain
  crashes in cubecl.** A test program cross-compiled for
  `x86_64-pc-windows-gnu` panicked with "Expected type vector.vector to
  implement dyn MaybeVectorizedType"; the same source built for Linux passes.
  The likely cause is the `linkme` tables pliron registers types through,
  which was not confirmed. The MSVC toolchain was not tried.
- **F29 (2026-12-23). Open: the q8_0 run hung T-PC's integrated GPU.** On an
  AMD Renoir through RADV, with the CPU busy with other builds, the 22.2 s
  German clip hit the kernel's graphics-ring timeout. The driver reset the
  ring and the test failed with a lost device. The kernel names the test as
  the process. The cause is not known, and it was not run there again. Until
  a run on a real GPU passes, the wgpu path is checked on software Vulkan
  only.

## Progress

The entries dated before 2026-12-08 were written on 2026-12-08 from the commit
history.

- **2026-11-23:** A1 landed on CPU fixtures (`bf4bb4a`), on Burn
  `=0.23.0-pre.2` and safetensors 0.4.
- **2026-11-27:** esp moved to safetensors 0.8 (`30debc5`; F2).
- **2026-11-30:** the workspace moved to Burn `=0.23.0-pre.3` (`6a77e3a`; F1).
- **2026-12-03:** `Config::stem_names`, `ConfigError::StemNames` and the
  `Device` re-export added for Woodshed's `audio-stems` (`ac1b2da`).
- **2026-12-08:** A1's open item 1 closed: the real BS-RoFormer SW checkpoint
  matches PyTorch on a GPU in f32 and in f16 (F22).
- **2026-12-08:** D1 to D4 ruled.
- **2026-12-08:** Step 0 landed: the weight reader and the cancellation type
  shared in `esp::audio`; the `SeparationModel` trait and `separation::load`,
  implemented for `BsRoformer`; the feature rows and stub modules for A2 and
  A3; the manifest with the BS-RoFormer SW row (A1's open item 3); the
  real-model test in f32 and f16; `LICENSES.md`.
- **2026-12-23:** A2 landed: `esp::audio::transcription`, ported from bunsen,
  reads NVIDIA's safetensors and q8_0 GGUF and returns timed words. Both rows
  are in the manifest (F23 to F29).

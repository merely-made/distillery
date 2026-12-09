# Licenses in this repository

**This repository: MPL-2.0.** Every file Mark wrote carries Exhibit A and the
SPDX tag `MPL-2.0`, per the
[license posture brief](../mere/design_docs/2026-08-22_license_posture_brief.md)
of 2026-08-22 (mere `design_docs/2026-08-22_license_posture_brief.md`). The
full text is in [`LICENSE`](LICENSE).

This file is the provenance ledger. It is the authority for what the relicense
tool (mere `scripts/relicense_headers.py`) skips: the backtick-quoted paths in
the **Retained licenses** table are never touched. Provenance comes before
license: a file gets Exhibit A only if Mark wrote it.

## Retained licenses

Third-party code keeps its own license and its own notices. Nothing here is
relicensed, and nothing here receives a Merely copyright line.

| Path | License | Upstream | Notice files |
|---|---|---|---|
| `support/patches/burn-remote` | MIT OR Apache-2.0 | [tracel-ai/burn](https://github.com/tracel-ai/burn); crates.io `burn-remote 0.23.0-pre.3`, Burn commit `9c0d3e5dad6a5fe82a4848db0f3353bdf0cb874b`, with the session-close patch | The `license` field of its `Cargo.toml`; import and patch record in `MERE-PATCH.md`. The directory holds no license text file |
| `support/patches/cubek-reduce` | MIT OR Apache-2.0 | [tracel-ai/cubek](https://github.com/tracel-ai/cubek) (`crates/cubek-reduce`); crates.io `cubek-reduce 0.3.1`, Cubek commit `245851cc83e95e179b91bc145c2b3a1e305bfdba` | `LICENSE-APACHE`, `LICENSE-MIT`; import and patch record in `MERE-PATCH.md` |
| `crates/esp/tests/fixtures/roformer/tiny.ckpt` | MIT (Watershed is MIT OR Apache-2.0, taken under MIT) | [edarbieto/watershed](https://github.com/edarbieto/watershed) at `1046832`, `crates/roformer/tests/fixtures/tiny.ckpt`, byte-identical (SHA-256 `fa3e3b53b05cb0ee2f6f749ee5b300d07a053cb3d366e186ebad0b93bc5b87a3`); random weights from its fixture generator, no trained model | `crates/esp/src/audio/separation/NOTICE.md` |
| `crates/esp/tests/fixtures/roformer/tiny.safetensors` | MIT (Watershed is MIT OR Apache-2.0, taken under MIT) | [edarbieto/watershed](https://github.com/edarbieto/watershed) at `1046832`, `crates/roformer/tests/fixtures/tiny.safetensors`, byte-identical (SHA-256 `ab31a350419f3f10a88ea241e8489d909112760ed918d4d168d36e03eafd4470`); synthetic audio and the reference outputs of the same random-weight model | `crates/esp/src/audio/separation/NOTICE.md` |

`support/patches/burn-remote` is consumed through `[patch.crates-io]` in the
root `Cargo.toml` and is excluded from the workspace. `support/patches/cubek-reduce`
is named by path from the two probe repros
(`crates/distillery/probe/repros/*/Cargo.toml`). Both are upstream's work
carrying upstream's terms, and both are outside the line ceiling
(`line-ceiling.toml`). `burn-remote` carries no license text file today: its
grant is recorded only in its manifest and in `MERE-PATCH.md`. Whether to add
`LICENSE-MIT` and `LICENSE-APACHE` there, and from which source, is open.

The two `roformer` fixtures are Watershed's files, taken unchanged with the
BS-RoFormer port. Their place in this table is open: see **Model weights**
below.

## Frozen evidence

None recorded.

## Derivatives carrying MPL-2.0 with an upstream notice retained

These are **not** skipped. Each file receives Exhibit A and Mark's copyright
line, and every upstream copyright line above it is kept verbatim. Apply with
`--retain-notice`, which preserves foreign copyright lines while replacing
Mark's own.

The basis is the brief's substantial-derivative rule. Watershed was taken on
2026-11-23 (audio plan A1). For demucs-rs, Mark ruled on 2026-12-08 "MPL header
plus NOTICE": a file ported from it carries an MPL-2.0 header that names
demucs-rs, its URL, its commit and Apache-2.0 and says the file was changed, and
the module's `NOTICE.md` carries the Apache-2.0 text, Meta's MIT Demucs notice
and the demucs.cpp credit.

| Files | Upstream | Upstream license | Notices |
|---|---|---|---|
| `crates/esp/src/audio/weights.rs`; `crates/esp/src/audio/separation/{chunks,config,layers,model,separate,stft}.rs`; `crates/esp/tests/separation_parity.rs`, `crates/esp/tests/separation/reference.rs`, `crates/esp/tests/audio/compare.rs` | [Watershed](https://github.com/edarbieto/watershed), `1046832` | MIT OR Apache-2.0, taken under MIT | Each keeps the Watershed copyright line in its seven-line header. Texts in `crates/esp/src/audio/separation/NOTICE.md`: Watershed, BS-RoFormer (Phil Wang, MIT), Music-Source-Separation-Training (Roman Solovyev, MIT) |
| Files whose header names demucs-rs or Demucs, under `crates/esp/src/audio/separation/htdemucs/`, `crates/esp/tests/htdemucs_parity.rs`, `crates/esp/tests/htdemucs/` and `crates/esp/tests/fixtures/htdemucs/` (they arrive with audio plan A3) | [demucs-rs](https://github.com/nikhilunni/demucs-rs), `9f156d0`; Meta's Demucs for a file written from the Python | Apache-2.0 (demucs-rs); MIT (Demucs) | `crates/esp/src/audio/separation/htdemucs/NOTICE.md`: the Apache-2.0 text, Meta's MIT Demucs notice and the demucs.cpp credit |
| Files whose header names bunsen, under `crates/esp/src/audio/transcription/`, `crates/esp/tests/transcription_parity.rs`, `crates/esp/tests/transcription/` and `crates/esp/tests/fixtures/parakeet/` (they arrive with audio plan A2) | [bunsen](https://github.com/zspacelabs/bunsen), `d6ce5ea` | MIT OR Apache-2.0, taken under MIT | `crates/esp/src/audio/transcription/NOTICE.md` |

**This section is deliberately not the skip list.** The tool reads only the
`## Retained licenses` and `## Frozen evidence` tables above. Adding a path
here documents a disposition; it does not exempt the path from receiving a
header.

The last two rows are written ahead of the ports. Each port confirms its row
is true when it lands, and edits only its own row. A file a port takes from
its upstream byte for byte (a test fixture, for one) is not a derivative: it
gets its own row under **Retained licenses** when it lands.

In `crates/esp/src/audio/`, `mod.rs`, `separation/mod.rs`,
`separation/plain.rs`, `separation/contract.rs`, `separation/loader.rs`,
`separation/htdemucs/mod.rs` and `transcription/mod.rs` are Mark's own and
carry the five-line header, as do `crates/esp/tests/audio/pinned.rs`,
`crates/esp/tests/separation_contract.rs` and the two ports' first test files.

## Written here after reading other work

Recorded for provenance. Each file named in this list says in its own comment
that it follows another project's design or computation and that the code is
this repository's own. On that statement nothing was copied and no notice is
owed. `crates/esp/README.md` acknowledges bunsen, qwen3-burn, llama.cpp and
transformers under Acknowledgements.

- `crates/esp/src/infer/decoder/body.rs`: the shape of `Body` follows the
  `CachedLm` and `StackedLm` traits of
  [bunsen](https://github.com/zspacelabs/bunsen) (MIT OR Apache-2.0).
- `crates/esp/src/infer/decoder/attention.rs`: the grouped-query attention
  wiring was informed by llama-burn in
  [tracel-ai/models](https://github.com/tracel-ai/models) (MIT OR Apache-2.0)
  and rebuilt on burn-nn primitives; `crates/esp/src/infer/decoder/mod.rs`
  says the same.
- `crates/esp/src/infer/gguf/`: the reader's design follows
  eidola-ai/qwen3-burn (MIT OR Apache-2.0), and the block layouts are those of
  llama.cpp (MIT), as the module's own comment says
  (`crates/esp/src/infer/gguf/mod.rs`).
- `crates/esp/src/infer/inkling/`: the computation and the checkpoint's layout
  are those of the Inkling 2 reference in
  [huggingface/transformers](https://github.com/huggingface/transformers)
  (`models/inkling2_loop`, Apache-2.0), read at commit `d1ef0a3f`
  (`crates/esp/src/infer/inkling/mod.rs`).
- `crates/esp/src/audio/separation/contract.rs`: written after reading
  Watershed's `crates/separation/src/lib.rs` (MIT OR Apache-2.0) at `1046832`.
  The trait shares that file's general shape (a model's sample rate, its stem
  names, a run with progress and cancellation); no text was copied, and
  Watershed's notice is carried by `crates/esp/src/audio/separation/NOTICE.md`
  in any case.

Two places do not fit that description. Both are open, and neither has a row
under **Derivatives** today.

- The Inkling 2 draft head, `draft.rs`, `draft_block.rs`, `draft_config.rs` and
  `draft_markov.rs` in `crates/esp/src/infer/inkling/`. Each cites vLLM's
  Inkling 2 drafter (Apache-2.0) at commit `eca2dfec` as the computation it
  follows, and `draft.rs` adds "The code is this crate's own". The parent
  module's comment (`crates/esp/src/infer/inkling/mod.rs`) calls the same head
  "ported from vLLM", and so does the summary of `inkling-body D38`
  (`design_docs/implementation_strategy/2026-11-20_inkling_body_plan.md`),
  under which the Rust was written from vLLM's source. The descriptions
  disagree. If the head is a port, it is a derivative of Apache-2.0 work and
  takes a row under **Derivatives** and a notice; if it is this crate's own
  code written from the computation, "ported" is loose and the head belongs in
  the list above. This ledger does not settle which.
- `crates/esp/src/infer/decoder/gpu_probe.rs`: the comment on `auto_backend`
  says it is "Copied from cubecl-wgpu's `graphics.rs`"
  ([tracel-ai/cubecl](https://github.com/tracel-ai/cubecl), MIT OR
  Apache-2.0). It is a seven-line function that answers Metal on macOS and
  Vulkan elsewhere. `device_override` beside it reads the environment variable
  cubecl's `get_device_override` reads and accepts the same values. No cubecl
  notice is carried for either: seven lines that choose between two constants
  are not a substantial portion of cubecl-wgpu, which is what the MIT notice
  condition attaches to. That reading has not been ruled.

## Model weights

No trained third-party weights are in the tree or in any crate.
`crates/esp/src/audio/models.json` and `crates/esp/src/embed/meaning_model.json`
pin the files a person fetches: each row records the published revision, every
file's size and SHA-256, and the license or the statement that none is
declared.

The weight files that are tracked are tiny random-weight models for tests.
Those under `crates/esp/tests/fixtures/inkling_tiny/`,
`crates/esp/tests/support/architectures/` and
`crates/esp-test-support/fixtures/` were made here by the reference scripts in
`crates/esp/tests/`. The two under `crates/esp/tests/fixtures/roformer/` are
Watershed's and are listed under **Retained licenses**. Whether a third
party's random-weight fixture is acceptable under the rule that third-party
weights are never committed has not been ruled. If the ruling is that it is
not, the two files are regenerated here, their rows leave the table and the
first sentence of this section stands without its qualifier.

## Published grants that arrived with a crate

None recorded. Eight tracked manifests set `publish = false`: `crates/mesh`,
`crates/mesh/probe`, `crates/distillery/probe` and, under it,
`native-fixture`, `remote-fixture`, `session-fixture`,
`repros/burn_browser_embedding` and `repros/cubek_browser_extrema`. Four set
no `publish` key: `esp`, `esp-testkit`, `distillery` and `mere-athanor`.
Whether any of those four names has a version on crates.io under another grant
was not checked when this ledger was written (2026-12-08).

## Exceptions under the fork/vendor criterion

**None.** The brief's §4 test admits nothing in this repository.

## A note on the discovery grep

The brief's patterns (`Permission is hereby granted`, `Apache License`,
`Licensed under`) over the tracked files outside `design_docs` hit, besides
this file, only `crates/esp/src/audio/separation/NOTICE.md` and
`support/patches/cubek-reduce/LICENSE-APACHE` and `LICENSE-MIT`. An unqualified
`Copyright` over the same files finds, besides this file and Mark's own lines,
the Watershed line in the ported files' headers, the three notices in that
`NOTICE.md`, and the two `cubek-reduce` license texts; every one is recorded
above. The patterns do not find a copy that carries no notice: the one known
is the `gpu_probe.rs` entry above. No tracked
file carries an SPDX line naming anything other than MPL-2.0 (2026-12-08).
`crates/esp/templates/*.json` were not audited for origin.

## How to add a file from elsewhere

1. Do not delete or rewrite the upstream copyright or license notice, ever.
2. Add its path to **Retained licenses** above with its license, upstream URL,
   and where its notice text lives, one path to a row: the tool reads a skip
   path only from a first cell that is exactly one backtick-quoted path. The
   tool then skips it automatically.
3. If it is a substantial derivative rather than a verbatim import, the brief's
   rule is MPL-2.0 on the derivative *with the upstream notice retained*;
   record it in that section so the distinction is not lost.
4. Never add `license-file` to an owned manifest.
5. Re-run `python ../mere/scripts/relicense_headers.py --repo . --audit` and
   confirm the owned source count moved by exactly what you expected.
6. A model family ported into `esp::audio` gets a `NOTICE.md` in its directory
   and a row under **Derivatives**.
7. Weights are never added. A model's files get a row in the manifest that
   pins them (`crates/esp/src/audio/models.json`), and the person fetches them.

# Distillery

Experimental local model execution, embeddings, audio stem separation,
distillation workshop, and peer compute coordination on [Burn](https://burn.dev/),
promoted from [Mere](https://github.com/merely-made/mere) on 2026-10-19 and
2026-11-03.

## Workspace

| Crate | Path | Role |
| --- | --- | --- |
| `esp` | [`crates/esp`](crates/esp) | Burn model execution: decoders (including Inkling/GGUF and grammar-constrained `OutputGrammar` / JSON Schema), embeddings (`EspGoalEmbedder`), and BS-RoFormer audio separation |
| `esp-testkit` | [`crates/esp-test-support`](crates/esp-test-support) | Shared deterministic fixtures and model-execution test helpers |
| `distillery` | [`crates/distillery`](crates/distillery) | Model producer surface, `DecisionDriver` turns, stage placement, and lease-bound remote Burn sessions |
| `mere-athanor` (`athanor`) | [`crates/athanor`](crates/athanor) | Standalone workspace: distillation furnace and workshop UI/worker proposing bounded graph edits and cleanups via Eidetic's `servitor` |
| `mere-mesh` | [`crates/mesh`](crates/mesh) | Peer compute job coordination and provenance over Murm's `murm-sync` and Eidetic's `stickleback` |

Standalone GPU, wasm, and remote session probes live under
`crates/distillery/probe/` and `crates/mesh/probe/`.

## Boundaries

Only `esp` touches Burn directly; `distillery` coordinates model turns and
remote device leases, and `mere-athanor` proposes bounded changes without
claiming graph-truth authority. Design documents and active plans live in
[`design_docs/DOC_README.md`](design_docs/DOC_README.md).

## Build and check

```sh
cargo test --workspace
cargo check --manifest-path crates/athanor/Cargo.toml --all-targets
```

Builds on stable Rust (`rust-toolchain.toml`, MSRV 1.97.1). `Cargo.lock` is
untracked (`house resolved show <commit>`); enable commit hooks with
`prek install` and run `prek run --all-files`.

## License

MPL-2.0 ([`LICENSES.md`](LICENSES.md)).

---

*This readme is periodically refreshed with an automated workflow. I edit as needed but take it with a grain of salt!*

# SmolLM2 across two hosts

The ignored `physical_stages::smollm2_physical_stages` test runs one coordinator
and stage on the first host and a second stage on the other. It uses fresh
fixture identities, signed mesh jobs, supervised leases, and direct Iroh stage
traffic. The SSH controller relays setup and the reclaim signal. This proves the
two physical Burn/wgpu executors. Installed Djinn and the personal roster have
their own gates.

Build the test on Linux with
`cargo test --release -p distillery --features inference-stages,inference-gpu --test inference_stages --no-run`.
Use the emitted executable and the same fresh copy of the prepared
`model-formats.redb` on each machine. The copies should be on the same absolute
path on both hosts and closed before copying. Use the `qualified_row` from
`f16-burn-wgpu.json` for `--row`.

To prepare the library from the pinned SmolLM2-360M-Instruct snapshot, follow
the source hashes in `crates/esp/tests/smollm2_360m_reference.json`. Set
`ESP_SMOLLM2_DIR` to the snapshot and `ESP_FORMAT_WORK_DIR` to the fresh
library directory. On a host with a discrete wgpu adapter, run the ignored
`measure_real_weight_format` test twice:

```sh
ESP_WEIGHT_FORMAT=bf16 ESP_WEIGHT_LOADER=burn-flex cargo test -p esp --features decoder-flex,decoder-wgpu,model-session --test weight_formats_real -- --ignored --exact measure_real_weight_format
ESP_WEIGHT_FORMAT=f16 ESP_WEIGHT_LOADER=burn-wgpu cargo test -p esp --features decoder-flex,decoder-wgpu,model-session --test weight_formats_real -- --ignored --exact measure_real_weight_format
```

Run the controller with key-based SSH available for both Linux hosts:

```sh
python crates/distillery/tests/support/run_physical_stages.py \
  --coordinator T-PC --worker S-PC --gpu integrated \
  --binary "$REMOTE_TEST" --library "$REMOTE_LIBRARY" --row "$QUALIFIED_ROW" \
  --coordinator-checkpoint "$REMOTE_CHECKPOINT" --receipt-dir "$LOCAL_RECEIPT_DIR"
```

The controller requires different Linux boot identities and matching binary and
library hashes. The resident baseline runs before the workers take leases.
Success compares the baseline, staged and recovered token IDs,
and verifies the second worker's exact lease was reclaimed and drained after
token three. The receipt reports stage traffic, time to the first staged token,
and peak process RSS on each host. Process RSS includes the coordinator's
reference and recovery and measures Linux host memory, without a separate device
allocation measurement. Private graph data and installed device identities are
out of scope for this fixture.

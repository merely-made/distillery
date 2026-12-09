# ESP audio plan receipts

## 2026-12-08. A1 real-model parity: BS-RoFormer SW against PyTorch

The runs behind F22 of the
[ESP audio plan](../../implementation_strategy/2026-11-23_esp_audio_plan.md).

Machine: Apple M4, integrated GPU through Metal, 16 GB. The model ran through
`Device::wgpu(DeviceKind::DefaultDevice)`, which the test prints as
`WgpuDevice { kind: DefaultDevice, backend: Auto }`, with the feature
`audio-separation-wgpu` (`burn/wgpu`, Burn 0.23.0-pre.3) in the release
profile. Distillery was at `e75a748` with the step 0 change in the working
tree.

### Inputs

All three files sat in the directory named by `ESP_ROFORMER_DIR`.

| File | Bytes | SHA-256 |
|---|---:|---|
| `BS-Rofo-SW-Fixed.ckpt` | 699412152 | `24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e` |
| `BS-Rofo-SW-Fixed.yaml` | 4613 | `f9fada9f94e5ba2d2e4600196299459294bc5f532b314c209cc156ac63e4329b` |
| `chunk.safetensors` | 2065052528 | `d5f73331911934570814ff7c43e40bc29881d56d3aa3832248464e02688ec2e4` |

The checkpoint and its config were fetched from the commit-pinned URLs in
`crates/esp/src/audio/models.json` and match the size and hash Watershed
records at `1046832`. The test checks both against the manifest row before it
loads them. `chunk.safetensors` is a PyTorch dump of one chunk, made by
Watershed's `tools/reference/dump_tensors.py` with
Music-Source-Separation-Training at
`5a3e16d1f7e6ac489bddbeb25069595527e170ce`, from a synthetic 24 s test signal.
Its generator is kept outside the repository, at
`Code/output/esp-audio/reference/make_test_song.py`.

### Command

```sh
ESP_ROFORMER_DIR=/Users/markik/Code/output/esp-audio/roformer \
  python3 /Users/markik/Code/tools/build_storage.py build --lane esp-audio \
  --cwd /Users/markik/Code/repos/distillery -- \
  test --release -p esp --features audio-separation-wgpu \
  --test separation_parity -j 6 -- --ignored --nocapture --test-threads=1
```

### Runs

The first run of the day, before step 0, compared the layers and the masks in
f32 only: 27 comparisons, the layers at most 8.8e-6 off against a limit of
1e-3 and all masks together at 8.0e-7.

With step 0 the two ignored tests, `real_model_in_half_stays_near_pytorch` and
`real_model_matches_pytorch`, ran six times. Runs 1 and 2 printed the f16
figures without asserting them. Runs 3 and 4 asserted one bound on all masks
together and one on the audio. Runs 5 and 6 are the tests as they landed,
with every stem's masks and audio asserted. Every run printed the same
figures to three digits, and both tests passed in each; a run of the two
tests took 73 to 75 s. The output of runs 1 to 4 is kept outside the
repository, at `Code/output/esp-audio/step0/real_model_runs.txt`.

Relative RMS error against PyTorch, all runs:

| Compared | f32 | f16 |
|---|---:|---:|
| Band split | 2.39e-7 | 2.39e-7 |
| Worst traced layer | 8.79e-6 (`freq_9`) | 1.18e-2 (`time_9`) |
| Final norm | 2.50e-6 | 3.87e-3 |
| All masks together | 8.02e-7 | 1.20e-3 |

Stem by stem. The level is the reference stem's RMS over the mix's. The audio
error is the RMS of the difference, over the stem's own RMS and over the
mix's.

| Stem | Level | f32 masks | f32 audio, of the stem | f32 audio, of the mix | f16 masks | f16 audio, of the stem | f16 audio, of the mix |
|---|---:|---:|---:|---:|---:|---:|---:|
| bass | 6.52e-1 | 1.85e-6 | 4.60e-6 | 3.00e-6 | 2.82e-3 | 7.87e-4 | 5.13e-4 |
| drums | 2.82e-1 | 6.66e-7 | 5.87e-6 | 1.66e-6 | 8.95e-4 | 1.12e-3 | 3.16e-4 |
| other | 6.56e-1 | 1.38e-6 | 5.08e-6 | 3.33e-6 | 2.42e-3 | 7.28e-4 | 4.78e-4 |
| vocals | 9.74e-6 | 2.17e-6 | 9.44e-5 | 9.19e-10 | 2.93e-3 | 1.10e-2 | 1.07e-7 |
| guitar | 3.81e-5 | 9.50e-7 | 6.71e-5 | 2.56e-9 | 1.21e-3 | 9.84e-3 | 3.75e-7 |
| piano | 2.92e-5 | 5.20e-6 | 7.51e-5 | 2.19e-9 | 6.04e-3 | 9.70e-3 | 2.83e-7 |

The test signal is synthetic: a bass line, a chord pad, noise-burst drums and
a lead tone. PyTorch's vocals, guitar and piano stems for it are 88 to 100 dB
under the mix. Timing and memory were not measured (A1's open item 2).

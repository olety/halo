# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-1gpu
- Best-use tracks: none
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/qwen3-4b-sft-1gpu

## What changed and why

Commit `264cb08c` over base `6fe2d75d` has 0 official H200 or B300 result sets for `qwen3-4b-sft-1gpu`. The separate H200 proof covers one point and has no judged repeat result. Base Halo trains `Qwen/Qwen3-4B-Instruct-2507` full BF16 SFT on one GPU with eager decoder ops, per-tensor AdamWBF16 launches, dense logits materialization, uncached GEMMs and synchronous Python imports. Commit `264cb08c` adds 11 opt-in `HALO_*` environment switches across 42 files. All 11 switches default off, are read via `halo/env.py`, and touch 0 benchmark kit or protected core files.

Qwen3-4B full SFT uses paired decoder CUDA graphs and batched AdamWBF16 updates to reduce launch overhead. The head computes loss in chunks over supervised tokens instead of building the full logits tensor. Compilation overlaps data loading.

## Result

Official 1x H200 and B300 `compare.py run` throughput for commit `264cb08c` against base `6fe2d75d` is NOT MEASURED across 0 official result sets. In `competition/submission.yaml`, `result.baseline`, `result.value`, `result.repeats`, `result.seed` and `result.points` stay empty. No judged multi-repeat result exists for these 12 reference points at 100 steps and seed 42: `1024x1`, `1024xmax`, `2048x1`, `2048xmax`, `4096x1`, `4096xmax`, `8192x1`, `8192xmax`, `16384x1`, `16384xmax`, `32768x1` and `32768xmax`. One 1x H200 exact-line attempt exited at 131.7 s before timing on missing `cuda.h` and `ptxas`. That exit is NOT MEASURED; a missing log never a measured zero.

Earlier Nebius H200 preview only: def6ed05 vs a6895119, not stock. In 3 cold pairs of 25 steps, seconds per step over steps 6 to 25 were 0.063673 to 0.064069 at 1024x1 and 0.564214 to 0.462072 at 8192x1. Both commits fell back from CUDA graph capture in 3/3 runs at 8192x1. The cause was not proved.

In a separate single-run (`n=1`) cold proof on one H200 at `1024x1` (not a judged multi-repeat run and not pooled with earlier parent measurements), the filed head (`264cb08c`) matched stock's input batch digest (`dd08cced5e27`) and passed the single-run finite-loss, digest, order, data, step-1 loss, and loss-band checks (`loss_mean` `1.079339` vs `1.078983` over steps 2–100 is not judged at `n=1`), measuring `7,273.59` to `15,875.15` tokens/s/GPU (`2.183×` steady-step rate, steps 6–100) and `43.0` to `23.4 s` kit launch-to-exit time (stock/head `1.838×`; separate outer wall `111.4` to `67.4 s`, `TT1` `26.224` to `14.917 s`); broader H200 timing context comes from earlier measurements on the parent commit (`def6ed05`).

## How to reproduce

```bash
env HALO_QWEN3_FAST_PATH=1 HALO_ADAMW_BF16_MULTI_TENSOR=1 HALO_EXACT_CHUNKED_HEAD_LOSS=1 HALO_ADAPTIVE_CAUSAL_ATTENTION=1 HALO_TUNABLE_GEMM=1 HALO_QWEN3_ASYNC_PRECOMPILE=1 HALO_TRAINER_HOST_FAST=1 HALO_TUNABLE_GEMM_CACHE=1 HALO_PARALLEL_PYCACHE=1 HALO_LAZY_IMPORTS=1 HALO_TUNABLE_GEMM_FIXED_SHAPES_ONLY=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 1024x1
```

Requires 1 H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Run once on base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2` and once on `264cb08c` with separate `--root` directories; base ignores the 11 `HALO_*` variables. Empty-cache cold launch duration `run.minutes` is NOT MEASURED on H200.

run.minutes = 10 is a cached-input execution allowance in minutes. It is an estimate. Empty-cache Hub model and dataset downloads are NOT MEASURED.

## What it builds on

No external optimization code adapted beyond Halo and its dependencies.

## Platforms used

Nebius supplied rented H200 compute for earlier checks. A local RTX 4090 ran only a reduced proxy. Earlier per-row GPU-hours are unavailable. The separate cold pair on a rented Nebius H200 used 66.4 s (0.018 GPU-h) by the kit clock and 178.8 s (0.050 GPU-h) by the outer clock. Both are part of the same 39.93 min (0.67 GPU-h) shared across four rows. These times do not add together. Nebius Token Factory was not used.

## Limits

- The judged 12-point H200 and B300 sweeps and empty-cache duration are NOT MEASURED. The single-run H200 proof covers only `1024x1`.

No downstream quality evaluation. the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): other
- Reference row (optimization tracks): gemma4-26b-a4b-smpo-ep8
- Best-use tracks: none
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/gemma4-26b-a4b-smpo-ep8

## What changed and why

The SMPO path trims trailing padding, balances preference documents across ranks and computes softcapped completion scores in chunks. Fused updates reduce optimizer launches. HALO_EP_ARENA_BOUND=1 sizes the initial DeepEP arena using a shared estimate of the token load. It can still grow when needed.

## Result

Code parent 6506572b vs 6fe2d75d on 8 H200 GPUs, 4096x4, 100 steps, seed 42, n=2 per side. This is a non-judged exact-line sitting; NOT full multi-point compare.py run. The headline uses the cold pair.

Cold: 1510.409279 to 4258.540915 tokens/s/GPU (2.819462x). Kit launch to exit: 406.5 to 233.0 s (1.744635x).

Warm: 1517.153135 to 4271.743843 tokens/s/GPU (2.815631x). Kit launch to exit: 370.9 to 214.0 s (1.733178x).

Batch digests matched. Each base logged one arena growth, neither optimized run logged growth.

## How to reproduce

```bash
env HALO_SMPO_FAST_PATH=1 HALO_SMPO_DP_BALANCE=1 HALO_PARALLEL_PYCACHE=1 HALO_LAZY_IMPORTS=1 HALO_GEMMA4_ASYNC_PRECOMPILE=1 HALO_GEMMA4_COLD_STEP1_FAST=1 HALO_SMPO_STEP_FAST=1 HALO_EP_ARENA_BOUND=1 python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-smpo-ep8 --point 4096x4
```

run.minutes = 30 is a cached-input execution allowance in minutes. It is an estimate. Empty-cache Hub model and dataset downloads are NOT MEASURED.

## What it builds on

No external optimization code adapted beyond the Halo base and its dependencies.

## Platforms used

Nebius rental, 8 H200 GPUs. Nebius Token Factory was not used. Kit launches used 1224.4 s or 2.721 GPU-hours inside 1373.3 s of outer execution or 3.052 GPU-hours. The shared session used 8.29 GPU-hours across two rows. These times overlap. Total development GPU-hours for this row are unavailable.

## Limits

A wall gain is never a step win. A cold launch is not a warm launch. No downstream quality evaluation. the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

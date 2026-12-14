# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: none
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/nemotron-3.5-lightning-sft-ep8

## What changed and why

The Nemotron-H path pipelines the Mamba-2 scan and fuses gated RMS normalization. It keeps eligible activations within a memory budget and computes cross-entropy in chunks to avoid a full logits buffer. Multi-tensor optimizer updates and overlapping compilation with startup reduce launch work.

## Result

Code parent 5533cf46 vs 6fe2d75d on 8 H200 GPUs, 4096x1, 25 steps, seed 42, n=1 per side. This is a non-judged exact-line sitting; NOT full multi-point compare.py run. The headline uses the cold pair.

Cold: 6406.251867 to 12615.268857 tokens/s/GPU (1.969212x). Kit launch to exit: 77.2 to 39.7 s (1.944584x).

Batch digests matched. Only the cold pair ran. No warm measurement.

## How to reproduce

```bash
env HALO_NEMOTRON_FAST_PATH=1 HALO_NEMOTRON_ASYNC_PRECOMPILE=1 HALO_ADAMW_BF16_MULTI_TENSOR=1 HALO_EP_STEP_FAST=1 HALO_PARALLEL_PYCACHE=1 HALO_LAZY_IMPORTS=1 HALO_NEMOTRON_COLD_STEP1_OPT=1 HALO_NEMOTRON_LAUNCH_FAST=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x1
```

run.minutes = 10 is a cached-input execution allowance in minutes. It is an estimate. Empty-cache Hub model and dataset downloads are NOT MEASURED.

## What it builds on

https://github.com/state-spaces/mamba (Tri Dao and Albert Gu, Apache-2.0, commit e9594ce1c732d97440f0332fdc43170a2294dbfa; gated RMSNorm and Mamba-2 Triton SSD scan kernels adapted in halo/kernels/gated_rms_norm.py, halo/kernels/mamba2_scan/forward.py and halo/kernels/mamba2_scan/backward.py)

## Platforms used

Nebius rental, 8 H200 GPUs. Nebius Token Factory was not used. Kit launches used 116.9 s or 0.260 GPU-hours inside 265.7 s of outer execution or 0.590 GPU-hours. Including 229 s of prefetch gives 1.099 GPU-hours. The shared session used 7.10 GPU-hours across three rows. These times overlap. Total development GPU-hours for this row are unavailable.

## Limits

A wall gain is never a step win. A cold launch is not a warm launch. No downstream quality evaluation. the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

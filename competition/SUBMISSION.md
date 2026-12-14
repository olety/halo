# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): other
- Reference row (optimization tracks): nemotron-3.5-lightning-smpo-ep8
- Best-use tracks: none
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/nemotron-3.5-lightning-smpo-ep8

## What changed and why

The Nemotron-H path pipelines Mamba-2 scans and batches optimizer updates. It keeps padded preference batches for routing and leaves HALO_SMPO_FAST_PATH unset. HALO_NEMOTRON_LOGIT_HEADROOM=1 defers the full FP32 logits cast and checks available memory before retaining mixer graphs.

## Result

Code parent eba7f91e vs 6fe2d75d on 8 H200 GPUs, 4096x4, 100 steps, seed 42, n=2 per side. This is a non-judged exact-line sitting; NOT full multi-point compare.py run. The headline uses the cold pair.

Cold: 1463.542465 to 2563.650871 tokens/s/GPU (1.751675x). Kit launch to exit: 334.6 to 210.6 s (1.588794x).

Warm: 1464.130973 to 2564.776930 tokens/s/GPU (1.751740x). Kit launch to exit: 311.9 to 197.6 s (1.578441x).

Batch digests matched. All four runs logged arena growth from 18432 to 29952 after step 1. No later growth was logged.

## How to reproduce

```bash
env HALO_NEMOTRON_FAST_PATH=1 HALO_NEMOTRON_SINGLE_PASS=1 HALO_NEMOTRON_SINGLE_PASS_MEMORY=0.6 HALO_NEMOTRON_FUSED_BLOCK_NORM=1 HALO_MAMBA2_SCAN_PIPELINED=1 HALO_NEMOTRON_FAST_ATTENTION=1 HALO_NEMOTRON_EXACT_EP_PLAN=1 HALO_NEMOTRON_COMPACT_MOE=1 HALO_NEMOTRON_COMPACT_SINGLE_PASS=0 HALO_NEMOTRON_FP8_SAVED_MOE=0 HALO_NEMOTRON_FP8_GEMM=0 HALO_NEMOTRON_TUNABLE_GEMM=0 HALO_NEMOTRON_EP_OVERLAP=0 HALO_NEMOTRON_SYNC_GRAPH_OPT=1 HALO_ADAMW_BF16_MULTI_TENSOR=1 HALO_EP_STEP_FAST=1 HALO_NEMOTRON_ASYNC_PRECOMPILE=1 HALO_PARALLEL_PYCACHE=1 HALO_LAZY_IMPORTS=1 HALO_NEMOTRON_COLD_STEP1_OPT=1 HALO_NEMOTRON_LOGIT_HEADROOM=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```

run.minutes = 30 is a cached-input execution allowance in minutes. It is an estimate. Empty-cache Hub model and dataset downloads are NOT MEASURED.

## What it builds on

https://github.com/state-spaces/mamba (Tri Dao and Albert Gu, Apache-2.0, commit e9594ce1c732d97440f0332fdc43170a2294dbfa; gated RMSNorm and Mamba-2 Triton SSD scan kernels adapted in halo/kernels/gated_rms_norm.py, halo/kernels/mamba2_scan/chunk_scan.py, halo/kernels/mamba2_scan/forward.py and halo/kernels/mamba2_scan/backward.py)

## Platforms used

Nebius rental, 8 H200 GPUs. Nebius Token Factory was not used. Kit launches used 1054.7 s or 2.344 GPU-hours inside 1192.4 s of outer execution or 2.650 GPU-hours. The full session used 6.50 GPU-hours including an interrupted alternative. These times overlap. Total development GPU-hours for this row are unavailable.

## Limits

A wall gain is never a step win. A cold launch is not a warm launch. No downstream quality evaluation. the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

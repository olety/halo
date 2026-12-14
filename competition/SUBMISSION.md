# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): nemotron-3.5-lightning-offline-grpo-ep8
- Best-use tracks: modal
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/nemotron-3.5-lightning-offline-grpo-ep8

## What changed and why

The offline GRPO path removes batch padding, resets state at document boundaries and restores the original layout after the model pass. The Nemotron-H blocks use a pipelined Mamba-2 scan, direct attention and compact expert computation. Ranks share compilation work at startup.

## Result

The exact command on `333e036a` ran against stock `6fe2d75d` at `6144x8` on eight Modal H200s. The first launch reached 4.156x the stock rate. The second reached 4.144x. With one cold run and one warm run per side, this is not an official `n >= 3` verdict.

On the cold launch the rate rose from 4.999558 to 20.778952 samples/s/GPU, a 4.156x gain. Kit launch time fell from 337.2 to 169.9 s, a 1.985x speedup. Outer wall time fell from 371.7 to 184.9 s and time to first step from 163.929 to 123.430 s.

On the warm launch the rate rose from 4.999255 to 20.715011 samples/s/GPU, a 4.144x gain. Kit launch time fell from 305.8 to 138.1 s, a 2.214x speedup. Outer wall time fell from 338.3 to 154.0 s and time to first step from 138.320 to 91.434 s.

All four launches matched the input batch digest `02c3ebd49f2037f64ba127c19d0c379aaa2b6ccc7f2846503a34ab6a593b12df` and canonical rollout digest `41fa6a12783ba30cac5276b7bb7eaa9315932d2f5ab6157a51f372f50841f5b5`. That does not imply identical losses, outputs or logprobs. Arena growth NOT MEASURED (no arena marker logged in launch.log or output/log/run.log; a missing log never means zero).

The separate c58356a1 parent preview vs 6fe2d75d used 8 H200 GPUs, 6144x8, 100 steps, seed 42, n=1. 5.0093 to 21.0092 samples/s/GPU (4.1940x), verdict.pass=false. Combined launch time 324.2 s, aggregate only. Per-side kit launch seconds NOT MEASURED (not returned). Arena growth NOT MEASURED. A missing log never means zero.

## How to reproduce

```bash
env HALO_NEMOTRON_FAST_PATH=1 HALO_NEMOTRON_COMPACT_MOE=1 HALO_NEMOTRON_FAST_ATTENTION=1 HALO_MAMBA2_SCAN_PIPELINED=1 HALO_NEMOTRON_ASYNC_PRECOMPILE=1 HALO_PARALLEL_PYCACHE=1 HALO_LAZY_IMPORTS=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

run.minutes = 15 is a cached-input execution allowance in minutes. It is an estimate. Empty-cache Hub model and dataset downloads are NOT MEASURED.

## What it builds on

https://github.com/state-spaces/mamba (Tri Dao and Albert Gu, Apache-2.0, commit e9594ce1c732d97440f0332fdc43170a2294dbfa; gated RMSNorm and Mamba-2 Triton SSD scan kernels adapted in halo/kernels/gated_rms_norm.py, halo/kernels/mamba2_scan/chunk_scan.py, halo/kernels/mamba2_scan/forward.py and halo/kernels/mamba2_scan/backward.py)

## Platforms used

Modal provided eight H200 GPUs for the exact command of 333e036a because Nebius lacked eight-GPU capacity. The four launches used 2.113 GPU-hours on the kit clock and 2.331 GPU-hours on the outer clock, or 2.475 GPU-hours with 65 s of prefetch. These execution times overlap. They do not give total account GPU-hours. The earlier c58356a1 preview on eight rented Nebius H200s used 0.720 GPU-hours within a shared 17.60 GPU-hour session. Nebius Token Factory was not used. Total development GPU-hours are unavailable.

## Limits

Each side ran once cold and once warm. This was not an official n>=3 comparison. Mean loss over steps 2-100 was not judged. Matching input batch digests do not prove bit-identical outputs, losses, or logprobs. A wall gain is never a step win. A cold launch is not a warm launch. No downstream quality evaluation. A local file inventory had to include the two directory symlinks `.agents/skills` and `.claude/skills` omitted by the original walker. The check used the inclusive hash and negative controls, not an unmodified walker pass. the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

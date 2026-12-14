# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): other
- Reference row (optimization tracks): gpt-oss-20b-smpo-ep8
- Best-use tracks: none
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/gpt-oss-20b-smpo-ep8

## What changed and why

The SMPO path scores completions in chunks instead of building dense logits for the entire sequence. Fused GPT-OSS kernels and batched AdamWBF16 updates reduce dispatch work. HALO_EP_ARENA_BOUND=1 uses shared sequence length bounds to size the first DeepEP arena. The same in-memory wrapper selects FlashAttention-3 on both sides because FlashAttention-4 is unavailable on this Hopper setup.

## Result

Code parent 886ed035 vs 6fe2d75d on 8 H200 GPUs, 4096x4, 100 steps, seed 42, n=2 per side. This is a non-judged exact-line sitting; NOT full multi-point compare.py run. The headline uses the cold pair.

Cold: 2883.484801 to 8198.693148 tokens/s/GPU (2.843328x). Kit launch to exit: 213.6 to 102.9 s (2.075802x).

Warm: 2885.845052 to 8224.489372 tokens/s/GPU (2.849941x). Kit launch to exit: 188.4 to 76.3 s (2.469201x).

Batch digests matched. Both runs on each side used FlashAttention-3. Each base logged one arena growth, neither optimized run logged growth.

## How to reproduce

```bash
env HALO_GPTOSS_FAST_PATH=1 HALO_GPTOSS_MOE_BW=1 HALO_GPTOSS_FAST_PATH_MEM=1 HALO_GPTOSS_TUNABLE_GEMM=1 HALO_GPTOSS_FIXED_STEP_FAST=1 HALO_GPTOSS_ASYNC_PRECOMPILE=1 HALO_GPTOSS_LEAN_BUILD=1 HALO_ADAMW_BF16_MULTI_TENSOR=1 HALO_ADAMW_BF16_FUSED_CLIP=1 HALO_SUPERVISED_ROWS_LOSS=1 HALO_PARALLEL_PYCACHE=1 HALO_LAZY_IMPORTS=1 HALO_GPTOSS_EP_PLACEMENT=0 HALO_GPTOSS_FUSED_AUX_LOSS=0 HALO_GPTOSS_FP8_SAVED_ACTS=0 HALO_SMPO_FAST_PATH=1 HALO_SMPO_PROMPT_ONCE=0 HALO_SMPO_DP_BALANCE=0 HALO_SMPO_DP_BALANCE_PAIRS=0 HALO_SMPO_PRIVATE_MAPS=1 HALO_EP_ARENA_BOUND=1 python3 -B -c 'import sys,runpy; from scripts.benchmarks.reference import launching as launch; stock=launch.launch_overrides; fa="--attn_implementation=flash_attention_3"; launch.launch_overrides=lambda *a,**k:[*stock(*a,**k),fa]; sys.argv.pop(0); runpy.run_path(sys.argv[0],run_name="__main__")' scripts/benchmarks/reference/compare.py measure gpt-oss-20b-smpo-ep8 --point 4096x4
```

run.minutes = 20 is a cached-input execution allowance in minutes. It is an estimate. Empty-cache Hub model and dataset downloads are NOT MEASURED.

## What it builds on

No external optimization code adapted beyond the Halo base and its dependencies.

## Platforms used

Nebius rental, 8 H200 GPUs. Nebius Token Factory was not used. Kit launches used 581.2 s or 1.292 GPU-hours inside 715.5 s of outer execution or 1.590 GPU-hours. The shared session used 8.29 GPU-hours across two rows. These times overlap. Total development GPU-hours for this row are unavailable.

## Limits

A wall gain is never a step win. A cold launch is not a warm launch. No downstream quality evaluation. the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

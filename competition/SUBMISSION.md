# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/qwen3-4b-sft-lora-1gpu

## What changed and why

The Qwen3 LoRA path captures a CUDA graph on short inputs and uses fused decoder blocks on larger inputs. On Hopper, frozen base GEMMs use FP8 while adapters stay in BF16. A checkpointing plan and chunked loss reduce peak memory.

## Result

Code parent c8a87931. The kit compared 35ea58cb against 6fe2d75d on 1 H200, seed 42, 100 steps, n=1 per side. Geometric mean over 10 distinct paired points: 9,758.2 to 20,170.3 tokens/s/GPU (2.0670x). The code in c8a87931 matches 26a4b9dc. 10-point partial, one run per side (n=1), not a judged 3-repeat comparison.

| Point | Base (tokens/s/GPU) | Timed parent (tokens/s/GPU) | Base s/1M | Parent s/1M | Rate ratio | Runs per side |
|---|---:|---:|---:|---:|---:|---:|
| 1024x1 | 2766.5 | 19747.0 | 361.470 | 50.641 | 7.1379x | 1 |
| 1024x32 | 15929.1 | 27218.0 | 62.778 | 36.740 | 1.7087x | 1 |
| 2048x1 | 5588.4 | 21905.9 | 178.944 | 45.650 | 3.9199x | 1 |
| 2048x32 | 15692.4 | 25834.8 | 63.725 | 38.707 | 1.6463x | 1 |
| 4096x1 | 11032.0 | 21437.2 | 90.646 | 46.648 | 1.9432x | 1 |
| 4096x16 | 14675.2 | 23793.3 | 68.142 | 42.029 | 1.6213x | 1 |
| 8192x1 | 12021.9 | 19782.8 | 83.181 | 50.549 | 1.6456x | 1 |
| 8192x8 | 13041.0 | 20484.7 | 76.681 | 48.817 | 1.5708x | 1 |
| 16384x1 | 10366.7 | 15916.6 | 96.463 | 62.828 | 1.5354x | 1 |
| 32768x1 | 7699.0 | 11138.0 | 129.887 | 89.783 | 1.4467x | 1 |
| seq 16k, largest batch that fits (4) | - | - | - | - | - | H200 NOT MEASURED |
| seq 32k, largest batch that fits (2) | - | - | - | - | - | H200 NOT MEASURED |

In a separate single-run (`n=1`) cold proof on one H200 at `1024x1` (not a judged multi-repeat run and not pooled with the parent figure), commit `26a4b9dc` (the code- and manifest-identical parent of filed `c8a87931`, which edited only `competition/SUBMISSION.md`) matched stock's input batch digest (`dd08cced5e27`) and passed the single-run finite-loss, digest, order, data, step-1 loss, and loss-band checks (`loss_mean` `0.985087` vs `0.984661` over steps 2–100 is not judged at `n=1`), measuring `2,792.33` to `19,806.77` tokens/s/GPU (`7.093×` steady-step rate, steps 6–100) and `65.3` to `36.3 s` kit launch-to-exit time (stock/head `1.799×`; separate outer wall `122.1` to `92.6 s`, `TT1` `26.228` to `27.015 s`); the filed row retains the parent commit's (`35ea58cb`) H200 timing (`9,758.2` to `20,170.3` tokens/s/GPU, `2.0670×` geometric mean over a 10-point partial, one run per side `n=1`, not a judged 3-repeat comparison; `16384x4` and `32768x2` not measured).

One H200 check attempt on `26a4b9dc` stopped during offline dataset preparation before launching `run.command`. That stop is NOT MEASURED; a missing log never a measured zero. A home figure never an H200 one, a cold launch never a warm one, a wall gain is never a step win, and a stand-in never the row.

## How to reproduce

```bash
env HALO_SFT_QWEN3_FUSED_LORA_BLOCK=1 HALO_QWEN3_FUSED_LORA_V2=1 HALO_LORA_BASE_FP8=1 HALO_QWEN3_HOST_COLLAPSE=1 HALO_FUSED_CHUNKED_HEAD_LOSS=1 HALO_SFT_PLANNED_MICRO_BATCH=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 1024x1
```

Requires 1 H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Run once on base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2` and once on this commit with separate `--root` directories; base ignores the six `HALO_*` variables. Empty-cache cold launch duration `run.minutes` is NOT MEASURED on H200.

run.minutes = 10 is a cached-input execution allowance in minutes. It is an estimate. Empty-cache Hub model and dataset downloads are NOT MEASURED.

## What it builds on

No external optimization code adapted beyond Halo and its dependencies.

## Platforms used

Nebius supplied a rented H200 for 35ea58cb. A local RTX 4090 ran the reduced stand-in. Earlier per-row GPU-hours are unavailable. The separate cold pair on a rented Nebius H200 used 101.6 s (0.028 GPU-h) by the kit clock and 214.7 s (0.060 GPU-h) by the outer clock. Both are part of the same 39.93 min (0.67 GPU-h) shared across four rows. These times do not add together. Nebius Token Factory was not used.

## Limits

- `16384x4` and `32768x2` are H200 NOT MEASURED and omitted from the 10-point geometric mean; `run.minutes` from an empty cache is NOT MEASURED.

FP8 trades precision for speed. Kit loss checks are not a downstream quality test. the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

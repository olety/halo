# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/muse-glimmer-30b-sft-lora-1gpu

## What changed and why

Glimmer uses a fused LoRA decoder block and a per-layer checkpointing plan. Frozen base GEMMs use FP8 on Hopper while adapters stay in BF16. Chunked head loss avoids materializing dense logits and the unused vision tower moves to CPU.

## Result

Code parent a7b7b525. The kit compared 509a4d19 against 6fe2d75d on 1 H200, seed 42, 25 steps, n=3 per side. Geometric mean over 9 distinct paired points: 2,311.2 to 4,821.3 tokens/s/GPU (2.0860x). At 32768x1 only the parent fit, at 4238.0 tokens/s/GPU. That point is excluded from the mean. The 16384x1 measurement covers two labels and counts once.

| Point | Base (tokens/s/GPU) | Timed parent (tokens/s/GPU) | Base s/1M | Parent s/1M | Rate ratio | Runs per side |
|---|---:|---:|---:|---:|---:|---:|
| 1024x1 | 1608.4 | 2938.9 | 621.753 | 340.268 | 1.8272x | 3 |
| 1024x16 | 2571.9 | 5328.4 | 388.819 | 187.674 | 2.0718x | 3 |
| 2048x1 | 2159.1 | 5173.3 | 463.160 | 193.301 | 2.3961x | 3 |
| 2048x8 | 2509.0 | 5166.5 | 398.572 | 193.556 | 2.0592x | 3 |
| 4096x1 | 2357.7 | 5584.8 | 424.141 | 179.058 | 2.3687x | 3 |
| 4096x5 | 2492.2 | 4918.8 | 401.245 | 203.303 | 1.9736x | 3 |
| 8192x1 | 2415.5 | 5204.7 | 413.998 | 192.132 | 2.1548x | 3 |
| 8192x2 | 2451.8 | 4927.6 | 407.871 | 202.940 | 2.0098x | 3 |
| 16384x1 | 2413.6 | 4773.2 | 414.322 | 209.501 | 1.9777x | 3 |

In a separate single-run (`n=1`) cold proof on one H200 at `8192x1` (not a judged multi-repeat run and not pooled with the parent figure), the filed head (`a7b7b525`) matched stock's input batch digest (`99e025dbe768`) and passed the single-run finite-loss, digest, order, data, step-1 loss, and loss-band checks (`loss_mean` `0.872203` vs `0.874024` over steps 2–25 is not judged at `n=1`), measuring `2,461.22` to `5,327.28` tokens/s/GPU (`2.164×` steady-step rate, steps 6–25) and `124.6` to `87.6 s` kit launch-to-exit time (stock/head `1.422×`; separate outer wall `171.3` to `134.5 s`, `TT1` `42.438` to `47.395 s`); the filed row retains the parent commit's (`509a4d19`) official Modal 1× H200 timing (`2,311.2` to `4,821.3` tokens/s/GPU, `2.0860×` geometric mean over `9` paired points at `3` repeats).

## How to reproduce

```bash
env HALO_FUSED_LORA_BLOCK_FP8=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 8192x1
```

Requires 1 H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Run once on base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2` and once on `a7b7b525` with separate `--root` directories; base ignores `HALO_FUSED_LORA_BLOCK_FP8`. Empty-cache cold launch duration `run.minutes` is NOT MEASURED. With the model cached on Modal H200, median head launch time at `8192x1` was 94.9 s, or 1.6 min.

run.minutes = 15 is a cached-input execution allowance in minutes. It is an estimate. Empty-cache Hub model and dataset downloads are NOT MEASURED.

## What it builds on

No external optimization code adapted beyond Halo and its dependencies.

## Platforms used

Modal ran the 9-point parent comparison on 1 H200 and separate CPU tests. A local RTX 4090 ran the reduced stand-in. Modal GPU-hours are unavailable. The separate cold pair on a rented Nebius H200 used 212.2 s (0.059 GPU-h) by the kit clock and 305.8 s (0.085 GPU-h) by the outer clock. Both are part of the same 39.93 min (0.67 GPU-h) shared across four rows. These times do not add together. Nebius Token Factory was not used.

## Limits

- Measured on one H200 only; no H100, B200 or B300 full-row run is included. The separate cold check covers one point, n=1 per side. Empty-cache launch time is NOT MEASURED.

FP8 trades precision for speed. Kit loss checks are not a downstream quality test. the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

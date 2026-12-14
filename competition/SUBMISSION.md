# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/inkling2-mini-sft-lora-1gpu

## What changed and why

Inkling uses a CUDA graph and Triton kernels for the repeated decoder calls. The frozen expert backward pass computes router gradients without saving the full expert output. Chunked softcapped cross-entropy limits logits storage.

## Result

Code parent 88cf8df4. The kit compared 3103b13e against 6fe2d75d on 1 H200, seed 42, 25 steps, n=3 per side. Geometric mean over 9 distinct paired points: 2,440.3 to 6,502.2 tokens/s/GPU (2.66449x). The 16384x1 measurement covers two labels and counts once.

| Point | Base (tokens/s/GPU) | Timed parent (tokens/s/GPU) | Base s/1M | Parent s/1M | Rate ratio | Runs per side |
|---|---:|---:|---:|---:|---:|---:|
| 1024x1 | 1172.7 | 4816.8 | 852.740 | 207.607 | 4.1075x | 3 |
| 1024x16 | 2697.9 | 8379.4 | 370.654 | 119.340 | 3.1059x | 3 |
| 2048x1 | 2201.5 | 6252.3 | 454.230 | 159.941 | 2.8400x | 3 |
| 2048x8 | 2859.5 | 7778.1 | 349.714 | 128.565 | 2.7201x | 3 |
| 4096x1 | 2667.1 | 7071.0 | 374.945 | 141.422 | 2.6513x | 3 |
| 4096x5 | 2891.5 | 7007.7 | 345.840 | 142.701 | 2.4235x | 3 |
| 8192x1 | 2731.9 | 6535.9 | 366.045 | 153.001 | 2.3924x | 3 |
| 8192x2 | 2806.4 | 6251.7 | 356.327 | 159.958 | 2.2276x | 3 |
| 16384x1 | 2606.2 | 5227.4 | 383.703 | 191.299 | 2.0058x | 3 |
| seq 32k, batch 1 | - | - | - | - | - | H200 NOT MEASURED |
| seq 32k, largest batch that fits | - | - | - | - | - | H200 NOT MEASURED |

In a separate single-run (`n=1`) cold proof on one H200 at `1024x1` (not promoted, making no faster claim, and not pooled with the parent figure), the filed head (`88cf8df4`) matched stock's input batch digest (`00d3069c4ff2`) and passed the single-run finite-loss, digest, order, data, step-1 loss, and loss-band checks (`loss_mean` `0.796571` vs `0.796262` over steps 2–25 is not judged at `n=1`); its kit launch-to-exit time rose from `80.0` to `86.9 s` (stock/head `0.921×`, slower — head time was `1.086×` stock, cold start included; separate outer wall `122.1` to `129.2 s`, `TT1` `57.108` to `78.674 s`), while steady-step throughput was `3.90×` stock (`1,232.73` to `4,805.15` tokens/s/GPU, steps 6–25); the filed row retains the parent commit's (`3103b13e`) official Brev 1× H200 figure (`2,440.3` to `6,502.2` tokens/s/GPU, `2.66449×` geometric mean over `9` unique paired points at `3` repeats; `32k` not measured).

## How to reproduce

```bash
env HALO_INKLING2_FAST_PATH=1 HALO_INKLING2_FROZEN_MOE=1 HALO_CHUNKED_SOFTCAPPED_CE=1 python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

Requires 1 H200 GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Run once on base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2` and once on `88cf8df4` with separate `--root` directories; base ignores the three `HALO_*` variables. Empty-cache cold launch duration `run.minutes` is NOT MEASURED on H200.

run.minutes = 10 is a cached-input execution allowance in minutes. It is an estimate. Empty-cache Hub model and dataset downloads are NOT MEASURED.

## What it builds on

No external optimization code adapted beyond Halo and its dependencies.

## Platforms used

NVIDIA Brev ran the timed parent on 1 H200. Earlier development used Nebius rental. A local RTX 4090 ran the reduced stand-in. Earlier per-row GPU-hours are unavailable. The separate cold pair on a rented Nebius H200 used 166.9 s (0.046 GPU-h) by the kit clock and 251.3 s (0.070 GPU-h) by the outer clock. Both are part of the same 39.93 min (0.67 GPU-h) shared across four rows. These times do not add together. Nebius Token Factory was not used.

## Limits

- `32768x1` and `32768xmax` are H200 NOT MEASURED and omitted from the 9-measurement geometric mean; `run.minutes` from an empty cache is NOT MEASURED.

No downstream quality evaluation. the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

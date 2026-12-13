# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category: sft-step-time
- Reference row: qwen3-4b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @olety
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

Base Halo (`6fe2d75d`) trains `Qwen/Qwen3-4B-Instruct-2507` with LoRA (`r=64`, `alpha=128`) on all seven linear projections per layer. It checkpoints all 36 layers, runs eager norms, rotary embeddings and PEFT LoRA modules, and materializes a dense `[tokens, 151936]` logits plane. This submission adds six opt-in environment switches and an automatic checkpointing plan without editing any protected core path or benchmark kit file.

Below 8,192 tokens per forward (`1024x1`, `2048x1` and `4096x1`), `HALO_QWEN3_HOST_COLLAPSE=1` removes host launch overhead. It lives in `halo/models/qwen3_host_collapse.py` and `halo/kernels/qwen3_host_collapse.py`. The path captures paired full-model forward and backward CUDA graphs with static gradient buffers and an in-graph L2 gradient norm. It also adds fused Triton decoder kernels, zero-sync chunked head cross-entropy and constant-time trainer step helpers.

At 8,192 tokens per forward and above, `HALO_SFT_QWEN3_FUSED_LORA_BLOCK=1` and `HALO_QWEN3_FUSED_LORA_V2=1` take over. Those paths live in `halo/models/qwen3_fused_lora_block.py`, `halo/models/qwen3_fused_lora_v2.py` and `halo/kernels/qwen3_fused_lora_v2.py`. They lazily pack frozen QKV and gate-up base weights and fuse shared-input Philox dropout with `lora_A` and RMSNorm reconstruction. They also fuse SwiGLU with down-projection preparation and run single-load Q and K normalization with rotary embedding.

With `HALO_LORA_BASE_FP8=1` (`halo/kernels/frozen_fp8_linear.py`), frozen base forward and input-gradient GEMMs run in block-scaled E4M3 FP8 on SM90 Hopper GPUs. The scaling uses 1x128 activation blocks and 128x128 weight blocks with FP32 accumulation, and the packed layers release their redundant BF16 weight copies. MLP bases switch to FP8 from 8,192 tokens and attention bases from 32,768 tokens by default, while trainable adapters stay in BF16.

Across all shapes, `gradient_checkpointing_plan: auto_if_eligible` (`halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`) measures one checkpointed step and selects per-layer checkpointing modes that fit device memory. `HALO_SFT_PLANNED_MICRO_BATCH=1` (`halo/models/micro_batch_dropout.py`, `halo/kernels/stock_dropout.py`) splits steps that would otherwise checkpoint into whole-sequence micro-batches of at least 8,192 tokens while preserving the exact stock Philox dropout masks. `HALO_FUSED_CHUNKED_HEAD_LOSS=1` (`halo/models/chunked_head_loss.py`, `halo/kernels/fused_chunked_ce.py`) scores supervised tokens in chunks over the frozen head with a fused in-place Triton cross-entropy kernel. Under v2 it uses supervised-only fused linear cross-entropy with `_foreach_add_` gradient accumulation, so no sequence length builds the dense logits plane. All six environment switches default off.

## Result

The ten measured points reach a 2.067x geometric-mean speedup on one H200 SXM GPU. Throughput rises from 9,758.2 to 20,169.8 tokens/s/GPU, and the arithmetic mean across the ten points is 2.418x. The fastest point is `1024x1` at 7.138x (361.5 to 50.64 seconds per 1M tokens). The slowest measured point is `32768x1` at 1.447x (129.9 to 89.78 seconds per 1M tokens). Across a 90M-token run with the 31.5 s `qwen3-4b-data-processing-cpu16` baseline on an Intel B200 node, the ten-point geometric mean gives end-to-end gain G = 2.0595. Training accounts for 9,223.0 s of the 9,255 s base run (p = 0.9966).

The filed command was launched at home on a reduced stand-in of the model and timed on the parent commit on H200, not yet proved live on the row.

All ten official points below come from parent commit `35ea58cb` against base `6fe2d75d` on one H200 SXM GPU. The runs used `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554` and `HuggingFaceH4/ultrachat_200k` `train_sft` at revision `8049631c405ae6576f93f445c6b8166f76f5505a`. Each launch ran 100 steps with steady throughput measured over steps 6 to 100, seed 42, three interleaved repeats per side and a 1.0% kit noise margin. The filed child differs from timed parent `35ea58cb` only in `competition/submission.yaml`, `competition/SUBMISSION.md`, one comment in `halo/models/streamed_lora_linear.py`, one docstring in `tests/cpu/models/test_qwen3_lora_stack.py` and restoring `skills/docs/docs-ownership.md` to base `6fe2d75d`.

| Point | Base (s / 1M tok) | Head (s / 1M tok) | Speedup | Status |
|---|---:|---:|---:|---|
| 1024x1 | 361.5 | 50.64 | 7.138x | Official H200 (parent `35ea58cb`, n=3, 1.0% margin) |
| 1024x32 | 62.78 | 36.74 | 1.709x | Official H200 (parent `35ea58cb`, n=3, 1.0% margin) |
| 2048x1 | 178.9 | 45.65 | 3.920x | Official H200 (parent `35ea58cb`, n=3, 1.0% margin) |
| 2048x32 | 63.73 | 38.71 | 1.646x | Official H200 (parent `35ea58cb`, n=3, 1.0% margin) |
| 4096x1 | 90.65 | 46.65 | 1.943x | Official H200 (parent `35ea58cb`, n=3, 1.0% margin) |
| 4096x16 | 68.14 | 42.03 | 1.621x | Official H200 (parent `35ea58cb`, n=3, 1.0% margin) |
| 8192x1 | 83.18 | 50.55 | 1.646x | Official H200 (parent `35ea58cb`, n=3, 1.0% margin) |
| 8192x8 | 76.68 | 48.82 | 1.571x | Official H200 (parent `35ea58cb`, n=3, 1.0% margin) |
| 16384x1 | 96.46 | 62.83 | 1.535x | Official H200 (parent `35ea58cb`, n=3, 1.0% margin) |
| 16384x4 | - | - | - | H200 NOT MEASURED |
| 32768x1 | 129.9 | 89.78 | 1.447x | Official H200 (parent `35ea58cb`, n=3, 1.0% margin) |
| 32768x2 | - | - | - | H200 NOT MEASURED |

In `competition/submission.yaml`, `result.*` and `run.minutes` stay at their template defaults in this tree until populated from the final measurement artifacts at hand-in.

## How to reproduce

```bash
env HALO_SFT_QWEN3_FUSED_LORA_BLOCK=1 HALO_QWEN3_FUSED_LORA_V2=1 HALO_LORA_BASE_FP8=1 HALO_QWEN3_HOST_COLLAPSE=1 HALO_FUSED_CHUNKED_HEAD_LOSS=1 HALO_SFT_PLANNED_MICRO_BATCH=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 1024x1
```

Run the command from a clean checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200 GPU. Run it once on base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2` and once on this commit, each with its own `--root` directory. The base commit ignores the six `HALO_*` environment variables, and both launches emit matching `batch_digests_sha256` values on their `REFERENCE_RESULT` lines. To run the full interleaved sweep across points, substitute `compare.py run qwen3-4b-sft-lora-1gpu --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2 --repeats 3` with the same six environment variables.

## What it builds on

No external optimization code is reused (`builds_on: []`). The implementation builds on Halo 1.3.0 (`6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`), PyTorch 2.11 (`torch.nn.functional._scaled_mm`, CUDA graphs and selective activation checkpointing) and Triton 3.6. It also uses PEFT 0.22 LoRA linear modules, Transformers 5.24 Qwen3 modeling code and the pinned public model and dataset releases. The 1x128 by 128x128 block-scaled E4M3 FP8 layout follows the DeepSeek-V3 report (`arXiv:2412.19437`), and selective activation recomputation follows `arXiv:2205.05198`.

## Platforms used

No partner best-use track is claimed (`partner_tracks: []`). Nebius Cloud supplied rented single-H200 GPU compute for development sweeps and the ten-point parent measurement, with total GPU-hours pending final box-log tally. No Nebius Token Factory use is claimed. A local workstation with one RTX 4090 GPU ran parity tests and the synthetic stand-in cold launch check, and local RTX 4090 timings are not reported as row speeds. Hugging Face Hub supplied the pinned `Qwen/Qwen3-4B-Instruct-2507` checkpoint and `HuggingFaceH4/ultrachat_200k` dataset.

## Limits

- `16384x4` and `32768x2` are `H200 NOT MEASURED` and omitted from the ten-point geometric mean.
- Cold launch wall time (`run.minutes`) and the `result.*` fields remain blank in `competition/submission.yaml` until final filing.
- `HALO_LORA_BASE_FP8=1` runs block-scaled FP8 base GEMMs on SM90 Hopper GPUs with CUDA 12.9 or later and keeps BF16 elsewhere. No H100, B200 or B300 run is included.
- The fused Qwen3 LoRA block and host-collapse CUDA graph path require a single-process CUDA LoRA run without CP, TP, PP, DeepSpeed, trainer FSDP, MTP heads or tree packing. They exclude DoRA, LoRA bias, multiple active adapters and trainable base weights.
- Block-scaled FP8 narrows frozen base weights and activations to E4M3 and relies on the kit loss checks instead of bit-exact parity. No downstream quality evaluation ran.
- `agents` in `competition/submission.yaml` lists verified harness-and-model session records only. Both sessions that contributed changes after `509a4d19` through `a6c63dfe` and the session for `025fea67` used Claude Opus 5.5 through Claude Code.

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

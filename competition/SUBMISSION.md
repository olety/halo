# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): nemotron-3.5-lightning-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/nemotron-3.5-lightning-tokenization-cpu16

## What changed and why

Halo reads local Parquet text in parallel and passes Arrow buffers to halo/model_loading/byte_level_bpe.c. The threaded byte-level BPE encoder processes a batch instead of calling Python once per row. The lazy tokenizer avoids loading the full tokenizer on the common path. Unsupported rows go back to the standard tokenizer.

## Result

Code parent 072ab728 carries the same program as 213f6029, timed on AMD against stock 6fe2d75d. A local 16-CPU launch independently confirmed output parity.

Whole sample, first 100,000 rows of FineWeb-Edu. AMD is primary. Intel is separate. Values are baseline / head, excluding the discarded warm-up. Preparation has no seed.

AMD, 213f6029 vs 6fe2d75d, n=3 per side: 6743752.5 to 221649128.6 text-tokens/s (32.8673x). Median launch-to-exit 31.1 / 12.7 s (2.449x). Summed stage CPU-seconds 527.110 / 15.910.

Intel, 213f6029 vs 6fe2d75d, n=3 per side: 4837446.3 to 158125301.2 text-tokens/s (32.6878x). Median launch-to-exit 41.5 / 18.6 s (2.231x). Summed stage CPU-seconds 739.250 / 23.070.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

run.minutes = 5 is a cached-input execution allowance in minutes. It is an estimate. Empty-cache Hub model and dataset downloads are NOT MEASURED.

## What it builds on

Hugging Face tokenizers, datasets and transformers; Apache Arrow and Parquet; GPT-2 byte mapping; Unicode character data. Droptops, https://github.com/Droptops/halo: Parquet decoding, concurrent compilation and loading, lexer design, Arrow handoff, in-memory rows and vocabulary parsing. See builds_on for the exact scope and sources.

## Platforms used

Modal B200 nodes, 16 pinned CPUs per run, 0 GPU-hours. No GPU computation. The local workstation checked parity separately. Per-row container minutes are unavailable.

## Limits

These measurements cover raw text only. They exclude chat templates and training. Startup can dominate small inputs. Stage rates and launch-to-exit times measure different work. the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

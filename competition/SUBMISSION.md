# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/mistral-small-4-tokenization-cpu16

## What changed and why

Halo reads local Parquet text in parallel and passes Arrow buffers to halo/model_loading/byte_level_bpe.c. The threaded byte-level BPE encoder processes a batch instead of calling Python once per row. The lazy tokenizer avoids loading the full tokenizer on the common path. Unsupported rows go back to the standard tokenizer.

## Result

Code parent 86e06491 carries the same program as 213f6029, timed on AMD against stock 6fe2d75d. A local 16-CPU launch independently confirmed output parity.

Whole sample, first 100,000 rows of FineWeb-Edu. AMD is primary. Intel is separate. Values are baseline / head, excluding the discarded warm-up. Preparation has no seed.

AMD, 213f6029 vs 6fe2d75d, n=3 per side: 6385158.0 to 214997006.7 text-tokens/s (33.6714x). Median launch-to-exit 31.5 / 13.4 s (2.351x). Summed stage CPU-seconds 546.030 / 17.660.

Intel, 213f6029 vs 6fe2d75d, n=3 per side: 5351496.0 to 179892582.5 text-tokens/s (33.6154x). Median launch-to-exit 35.6 / 15.8 s (2.253x). Summed stage CPU-seconds 669.020 / 21.010.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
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

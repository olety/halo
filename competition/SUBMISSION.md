# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gpt-oss-20b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/gpt-oss-20b-tokenization-cpu16

## What changed and why

Halo reads local Parquet text in parallel and passes Arrow buffers to halo/model_loading/byte_level_bpe.c. The threaded byte-level BPE encoder processes a batch instead of calling Python once per row. The lazy tokenizer avoids loading the full tokenizer on the common path. Unsupported rows go back to the standard tokenizer.

## Result

Code parent b1c9c9c5 carries the same program as 213f6029, timed on AMD against stock 6fe2d75d. A local 16-CPU launch independently confirmed output parity.

Whole sample, first 100,000 rows of FineWeb-Edu. AMD is primary. Intel is separate. Values are baseline / head, excluding the discarded warm-up. Preparation has no seed.

AMD, 213f6029 vs 6fe2d75d, n=3 per side: 5915990.9 to 205474980.8 text-tokens/s (34.7321x). Median launch-to-exit 31.1 / 12.5 s (2.488x). Summed stage CPU-seconds 575.560 / 15.600.

Intel, 213f6029 vs 6fe2d75d, n=3 per side: 4305194.2 to 149465044.5 text-tokens/s (34.7174x). Median launch-to-exit 42.3 / 18.5 s (2.286x). Summed stage CPU-seconds 760.890 / 21.790.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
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

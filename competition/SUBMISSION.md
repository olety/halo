# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/gemma4-26b-a4b-tokenization-cpu16

## What changed and why

Halo reads local Parquet text in parallel and passes Arrow buffers to halo/model_loading/gemma_spm_bpe.c. The threaded SentencePiece BPE encoder processes a batch instead of calling Python once per row. The lazy tokenizer avoids loading the full tokenizer on the common path. Unsupported rows go back to the standard tokenizer.

## Result

Code parent a9a996fd carries the same program as 213f6029, timed on AMD against stock 6fe2d75d. A local 16-CPU launch independently confirmed output parity.

Whole sample, first 100,000 rows of FineWeb-Edu. AMD is primary. Intel is separate. Values are baseline / head, excluding the discarded warm-up. Preparation has no seed.

AMD, 213f6029 vs 6fe2d75d, n=5 per side: 5065101.5 to 116329605.3 text-tokens/s (22.9669x). Median launch-to-exit 35.1 / 13.3 s (2.639x). Summed stage CPU-seconds 984.780 / 51.810.

Intel, 213f6029 vs 6fe2d75d, n=5 per side: 3540486.0 to 83623188.2 text-tokens/s (23.6191x). Median launch-to-exit 49.2 / 19.4 s (2.536x). Summed stage CPU-seconds 1420.140 / 76.880.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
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

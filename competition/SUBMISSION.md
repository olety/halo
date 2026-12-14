# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): muse-glimmer-30b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/muse-glimmer-30b-tokenization-cpu16

## What changed and why

Halo reads local Parquet text in parallel and passes Arrow buffers to halo/model_loading/byte_level_bpe.c. The threaded byte-level BPE encoder processes a batch instead of calling Python once per row. The lazy tokenizer avoids loading the full tokenizer on the common path. Unsupported rows go back to the standard tokenizer.

## Result

Code parent e4cdbe46 carries the same program as e9809809, timed on AMD against stock 6fe2d75d. A local 16-CPU launch independently confirmed output parity.

Whole sample, first 100,000 rows of FineWeb-Edu. AMD is primary. Intel is separate. Values are baseline / head, excluding the discarded warm-up. Preparation has no seed.

AMD, e9809809 vs 6fe2d75d, n=3 per side: 5227510.7 to 200622597.0 text-tokens/s (38.3782x). Median launch-to-exit 34.7 / 13.3 s (2.609x). Summed stage CPU-seconds 647.950 / 17.090.

Intel, 213f6029 vs 6fe2d75d, n=3 per side: 4022531.1 to 140516039.5 text-tokens/s (34.9322x). Median launch-to-exit 45.4 / 20.6 s (2.204x). Summed stage CPU-seconds 833.320 / 22.720.

The Intel measurement is for a different revision.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16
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

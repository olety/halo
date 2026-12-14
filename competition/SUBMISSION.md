# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/mistral-small-4-data-processing-cpu16

## What changed and why

Halo reads Parquet text in parallel and packs the encoded documents in the same process. The C sink in halo/data/pipeline/vector_pack_sink.c writes packed sequences directly to Arrow IPC, avoiding a second worker pool. Two C builds overlap with tokenizer setup. The loader reads the vocabulary through views and skips the unused attention mask for packed text. HALO_DP_COLD_COLLAPSE enables this path by default.

## Result

On AuthenticAMD family 26 model 2, code parent 34cd91e7 processed 209643.6 rows/s against 6817.1 for stock 6fe2d75d (30.7526x). Whole sample, stock / head: median processing 14.669 / 0.477 s. Median launch to exit 26.9 / 11.3 s (2.381x). Summed stage CPU-seconds 483.020 / 15.010 across the three measured launches per side.

The kit compared three interleaved cold launches per side after discarding one warm-up per side. No seed applies. The paired run used the reference comparison with a warm-up check and no Halo switch overrides. The measure command times one side. The docstring at halo/data/preprocessed/cold_builds.py:83 says off by default. All 11 runtime checks for HALO_DP_COLD_COLLAPSE default to true. Intel 6/207 on 34cd91e7: NOT MEASURED. The processing ratio is not an end-to-end training gain.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

run.minutes = 5 is a cached-input execution allowance. Download time with an empty cache is NOT MEASURED.

## What it builds on

Hugging Face tokenizers, datasets and transformers; Apache Arrow and Parquet; GPT-2 byte mapping; Unicode character data. Droptops, https://github.com/Droptops/halo: Parquet decoding, concurrent compilation and loading, lexer design, Arrow handoff, in-memory rows and vocabulary parsing. See builds_on for the exact scope and sources.

## Platforms used

Modal provided 16 pinned CPUs on one B200 node for the paired comparison on AuthenticAMD family 26 model 2. The eight launches including warm-ups took 153.0 s in total. The comparison took 156.9 s of wall time. No GPU computation.

## Limits

The sample covers the first 100,000 rows of FineWeb-Edu sample-10BT. The rate measures raw-text preparation, not training or full launch time. Chat and multimodal input are outside this measurement. Scope: the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

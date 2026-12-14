# Submission

## Track

- Track: opt-meta
- Model: unsloth/Muse-Spark-Open-816B-A42B
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): muse-spark-open-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @olety
- Branch of the public fork that holds the final code: sub/muse-spark-open-data-processing-cpu16

## What changed and why

Halo reads Parquet text in parallel and packs the encoded documents in the same process. The C sink in halo/data/pipeline/vector_pack_sink.c writes packed sequences directly to Arrow IPC, avoiding a second worker pool. Halo reads the Parquet footer once and reuses the IPC schema. It starts native compilation early and skips the unused attention mask for packed text. HALO_DATA_PROCESSING_FAST enables this path by default.

## Result

On GenuineIntel family 6 model 207, code parent f6216b18 processed 135135.1 rows/s against 4636.9 for stock 6fe2d75d (29.1432x). Whole sample, stock / head: median processing 21.566 / 0.740 s. Median launch to exit 37.6 / 16.1 s (2.335x). Summed stage CPU-seconds 720.110 / 23.020 across the three measured launches per side.

The kit compared three interleaved cold launches per side after discarding one warm-up per side. No seed applies. The paired run used the reference comparison with a warm-up check and no Halo switch overrides. The measure command times one side. HALO_ENCODER_HUGE_PAGES remains off by default. These are Intel measurements only. They do not update any AMD measurement. AMD 26/2 on f6216b18: NOT MEASURED. The processing ratio is not an end-to-end training gain.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-spark-open-data-processing-cpu16
```

run.minutes = 5 is a cached-input execution allowance. Download time with an empty cache is NOT MEASURED.

## What it builds on

Hugging Face tokenizers, datasets and transformers; Apache Arrow and Parquet; GPT-2 byte mapping; Unicode character data. Droptops, https://github.com/Droptops/halo: Parquet decoding, concurrent compilation and loading, lexer design, Arrow handoff, in-memory rows and vocabulary parsing. See builds_on for the exact scope and sources.

## Platforms used

Modal provided 16 pinned CPUs on one B200 node for the paired comparison on GenuineIntel family 6 model 207. The eight launches including warm-ups took 216.3 s in total. The comparison took 221.7 s of wall time. No GPU computation.

## Limits

The sample covers the first 100,000 rows of FineWeb-Edu sample-10BT. The rate measures raw-text preparation, not training or full launch time. Chat and multimodal input are outside this measurement. Scope: the submission loader and launcher of the organisers are NOT CHECKED (none is supplied).

## Acknowledgment

- Rules read and accepted by: @olety, 2026-12-02

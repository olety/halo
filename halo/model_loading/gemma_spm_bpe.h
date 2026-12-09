/* What: Public C11 API and design specification for Halo's exact SentencePiece-style BPE encoder
 *       targeting google/gemma-4-26B-A4B-it (2 of 16 CPU kit rows).
 * Why: Gemma 4 does not use ByteLevel or a regex pre-tokenizer; it uses normalizer Replace(" "->"▁"),
 *      a no-op Split(" ", MergedWithPrevious) pre-tokenizer, BPE with ignore_merges=false, and
 *      byte_fallback=true (<0x00>..<0xFF>). This dedicated core reproduces tokenizers 0.23.1 bit-for-bit
 *      while achieving O(1) L1/VocabSlot encoding on word pieces via a provably exact merge-barrier cut.
 * Invariant:
 *   1. Exactness of AddedVocabulary: plain non-normalized added tokens (normalized=lstrip=rstrip=
 *      single_word=0) match on raw UTF-8 bytes BEFORE Replace(" "->"▁") via a flat sorted-edge
 *      LeftmostLongest trie; complex flags or encode_special_tokens=1 hits fall back whole to Rust.
 *   2. Exactness of byte_fallback: every Unicode scalar value absent from single-char vocab maps to
 *      its UTF-8 bytes' <0xNN> token IDs before Word::merge_all (matching tokenizers model.rs:495-517);
 *      requiring all 256 <0xNN> tokens in vocab guarantees unk_token/fuse_unk is unreachable.
 *   3. Exactness of Merge-Barrier Cut Theorem: at model load, BFS fixpoints over the deduplicated
 *      live MergeMap compute RA(sp_id) (all initial symbols that can ever reach a left operand of
 *      any merge with LeftClosure(sp_id)) and RA(nl_id). Splitting between prev_sym and sp_id when
 *      prev_sym not in RA(sp_id) is mathematically proven to produce identical merges and tie-breaks
 *      to unsplit Word::merge_all, unlocking the 128 KiB L1 inline cache and 4 MiB VocabSlot table.
 *   4. Strict RFC 3629 UTF-8: any invalid byte rewinds the row and sets GEMMA_FB_INVALID_UTF8 so
 *      Python raises identical UnicodeDecodeError.
 */
#ifndef GEMMA_SPM_BPE_H
#define GEMMA_SPM_BPE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Cache geometry ---- */
#define GEMMA_L1_CACHE_BITS   13u
#define GEMMA_L1_CACHE_SLOTS  (1u << GEMMA_L1_CACHE_BITS) /* 8192 x 16 B = 128 KiB */
#define GEMMA_L2_CACHE_BITS   11u
#define GEMMA_L2_CACHE_SLOTS  (1u << GEMMA_L2_CACHE_BITS) /* 2048 x 32 B =  64 KiB */

/* ---- Added-token per-entry flags (same bitmask as encode_core.h) ---- */
#define GEMMA_ADDED_FLAG_SPECIAL     (1u << 0)
#define GEMMA_ADDED_FLAG_NORMALIZED  (1u << 1)
#define GEMMA_ADDED_FLAG_LSTRIP      (1u << 2)
#define GEMMA_ADDED_FLAG_RSTRIP      (1u << 3)
#define GEMMA_ADDED_FLAG_SINGLE_WORD (1u << 4)

#define GEMMA_ADDED_MODE_NONE     0
#define GEMMA_ADDED_MODE_INLINE   1 /* all non-empty added tokens are valid UTF-8, no strip/single_word/normalized */
#define GEMMA_ADDED_MODE_FALLBACK 2

/* ---- Status / error codes (identical values to encode_core.h) ---- */
#define GEMMA_OK               0
#define GEMMA_ERR_ARGS        -1
#define GEMMA_ERR_NOMEM       -2
#define GEMMA_ERR_OVERFLOW    -3
#define GEMMA_ERR_FALLBACK_CAP -4

/* ---- Whole-row fallback reasons (aligned with encode_core.h) ---- */
#define GEMMA_FB_NONE          0u
#define GEMMA_FB_INVALID_UTF8  2u
#define GEMMA_FB_ADDED_TOKEN   3u
#define GEMMA_FB_WORD_TOO_LONG 4u

/* ---- Input / options / chunk output structs (ABI-compatible with encode_core.h) ---- */
typedef struct {
    const uint8_t *ptr;
    int64_t        len;
} gemma_str_t;

typedef struct {
    const int32_t *eos;
    int64_t        n_eos;
    int64_t        cap;
    int32_t        has_cap;
    int32_t        encode_special_tokens;
    int32_t        use_piece_cache;   /* 0: disable the per-thread 9..16B L2 / legacy piece cache */
    int32_t        use_pair_barriers; /* 0: space/newline barriers only; 1: exact 128x128 pair barriers + fast scan */
} gemma_encode_opts_t;

typedef struct {
    int64_t  row_begin;
    int64_t  row_end;
    int32_t *ids;
    int64_t  ids_cap;
    int64_t  ids_len;
    int32_t *offsets;
    int64_t *fallback_rows;
    uint8_t *fallback_reasons;
    int64_t  fallback_cap;
    int64_t  n_fallback;
    int64_t  n_empty;
    int64_t  rows_done;
    int64_t  longest_uncut;
    int32_t  has_invalid_utf8;
    int32_t  status;
} gemma_chunk_out_t;

typedef struct gemma_model  gemma_model_t;
typedef struct gemma_worker gemma_worker_t;

/* Create immutable Gemma SPM-BPE model once at load.
 *
 * byte_fb_ids[256]    : vocab token IDs for "<0x00>" .. "<0xFF>" (all 256 required >= 0).
 * ascii_char_ids[128] : vocab token ID for 1-char ASCII string chr(b), or -1 if absent (uses byte_fb_ids[b]).
 *                       ascii_char_ids[' '] is ignored because Replace(" "->"▁") maps ' ' to sp_id.
 * sp_id               : vocab token ID for "▁" (U+2581, required >= 0).
 * nl_id               : vocab token ID for "\n" (or -1 if absent; used as secondary barrier when >= 0).
 * char_cps[n_chars], char_ids[n_chars] : single-codepoint vocab entries with cp >= 0x80 (including U+2581).
 * merge_{left,right,out}[n_merges]     : merges in rank order (last rank wins on duplicate pairs).
 * added_*             : added tokens (raw UTF-8 bytes, offsets, ids, flags).
 */
gemma_model_t *gemma_model_create(
    const int32_t  *byte_fb_ids,
    const int32_t  *ascii_char_ids,
    int32_t         sp_id,
    int32_t         nl_id,
    const uint32_t *char_cps,
    const int32_t  *char_ids,
    int64_t         n_chars,
    const int32_t  *merge_left,
    const int32_t  *merge_right,
    const int32_t  *merge_out,
    int64_t         n_merges,
    const uint8_t  *added_bytes,
    const int32_t  *added_offsets,
    const int32_t  *added_ids,
    const uint8_t  *added_flags,
    int32_t         n_added
);

/* Populate the ASCII-piece VocabSlot table with verified is_self bits.
 * Caller supplies vocab entries whose characters are strictly in {ASCII \ {' '}} U {'▁'}, with
 * every '▁' mapped back to raw byte ' ' (0x20). Runs parallel BPE self-verification across n_threads.
 * Returns number of verified self-tokens stored, or negative GEMMA_ERR_*.
 */
int64_t gemma_model_build_ascii_vocab(
    gemma_model_t *m,
    const uint8_t *ascii_tokens,
    const int64_t *offsets,
    const int32_t *ids,
    int64_t        n_tokens,
    int32_t        n_threads
);

void gemma_model_free(gemma_model_t *m);

/* Diagnostics / test controls. */
int32_t  gemma_model_added_mode(const gemma_model_t *m);
int32_t  gemma_model_uses_avx2(const gemma_model_t *m);
void     gemma_model_set_avx2(gemma_model_t *m, int32_t enable);
int32_t  gemma_model_barrier_cuts_enabled(const gemma_model_t *m);
void     gemma_model_set_barrier_cuts(gemma_model_t *m, int32_t enable);
int64_t  gemma_model_ra_sp_count(const gemma_model_t *m);
int64_t  gemma_model_ra_nl_count(const gemma_model_t *m);
uint64_t gemma_model_vocab_table_bytes(const gemma_model_t *m);

/* Per-thread worker lifecycle (64-byte aligned 128 KiB L1 cache + merge scratch). */
gemma_worker_t *gemma_worker_create(void);
void            gemma_worker_reset_cache(gemma_worker_t *w);
void            gemma_worker_free(gemma_worker_t *w);

int32_t gemma_encode_range(
    const gemma_model_t       *m,
    gemma_worker_t            *w,
    const gemma_str_t         *rows,
    const gemma_encode_opts_t *opts,
    gemma_chunk_out_t         *out
);

int32_t gemma_encode_chunks(
    const gemma_model_t       *m,
    gemma_worker_t *const     *workers,
    int32_t                    n_threads,
    const gemma_str_t         *rows,
    const gemma_encode_opts_t *opts,
    gemma_chunk_out_t         *chunks,
    int32_t                    n_chunks
);

void gemma_build_str_views(
    const uint8_t *data,
    const int64_t *starts,
    const int64_t *ends,
    int64_t        n_rows,
    gemma_str_t   *out_rows
);

#ifdef __cplusplus
}
#endif

#endif /* GEMMA_SPM_BPE_H */

/* byte_level_bpe.h — byte-level BPE with the Qwen2 pre-tokenizer over Unicode 16.0 character classes (C11).
 *
 * Drop-in native hot path for Qwen3 / Qwen2 byte-level BPE tokenizers (ignore_merges = false):
 *   1. 128 KiB per-thread direct-mapped 16-byte inline multi-token cache probed FIRST
 *      (8192 x 16 B: 8-byte zero-padded key + 64-bit packed payload for 1..3 tokens).
 *   2. Shared 4 MiB 16-byte VocabSlot table with explicit is_self bit (safe for ignore_merges=false).
 *   3. Exact tokenizers Word::merge_all (rank, pos) min-heap merge with stale-entry rule.
 *   4. Full Unicode 16.0 Qwen2 pre-tokenizer lexer via compact 2-stage table (~39.25 KiB) with
 *      bit-7 NFC_UNSAFE: provably NFC-invariant rows encode directly into caller's per-row
 *      id/offset buffers (zero gather copy); any row with NFC_UNSAFE or invalid UTF-8 rewinds
 *      and falls back whole to the existing Rust/Python path.
 *   5. Added-token matching folded into the lexer's '<' branch when all added tokens are plain
 *      ASCII tokens starting with '<' (verified at model creation; general fallback otherwise).
 *   6. Runtime-dispatched AVX2 ASCII+'<' pre-scan with bit-identical scalar SWAR twin
 *      (compiles cleanly with plain gcc -O2/-O3 on x86-64 without -march beyond SSE4.2).
 */
#ifndef HALO_BYTE_LEVEL_BPE_H
#define HALO_BYTE_LEVEL_BPE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Unicode 2-stage table encoding (matches gen_unicode_tables.py) ---- */
#define BPE_CLS_OTHER       0u    /* [^\s\p{L}\p{N}] */
#define BPE_CLS_LETTER      1u    /* \p{L}: Lu|Ll|Lt|Lm|Lo */
#define BPE_CLS_NUMBER      2u    /* \p{N}: Nd|Nl|No */
#define BPE_CLS_SPACE       3u    /* \s \ [\r\n]: White_Space excluding \r, \n */
#define BPE_CLS_NEWLINE     4u    /* [\r\n]: U+000A, U+000D only */
#define BPE_CLS_MASK        0x07u
#define BPE_FLAG_NFC_UNSAFE 0x80u /* bit 7: not provably NFC-invariant in arbitrary context */

#define BPE_U16_BLOCK_SHIFT 8u
#define BPE_U16_BLOCK_SIZE  256u
#define BPE_U16_STAGE1_SIZE 4352u /* 0x110000 >> 8 */

/* ---- Cache geometry ---- */
#define BPE_L1_CACHE_BITS   13u
#define BPE_L1_CACHE_SLOTS  (1u << BPE_L1_CACHE_BITS) /* 8192 slots x 16 B = 128 KiB */

/* ---- Added-token per-entry flags (passed to bpe_model_create) ---- */
#define BPE_ADDED_FLAG_SPECIAL     (1u << 0)
#define BPE_ADDED_FLAG_NORMALIZED  (1u << 1)
#define BPE_ADDED_FLAG_LSTRIP      (1u << 2)
#define BPE_ADDED_FLAG_RSTRIP      (1u << 3)
#define BPE_ADDED_FLAG_SINGLE_WORD (1u << 4)

/* ---- Added-token handling modes (selected automatically at load) ---- */
#define BPE_ADDED_MODE_NONE      0 /* no added tokens */
#define BPE_ADDED_MODE_LT_INLINE 1 /* all added tokens are plain ASCII starting with '<' */
#define BPE_ADDED_MODE_FALLBACK  2 /* tokenizer breaks '<' / plain-match assumption */

/* ---- Status / error codes ---- */
#define BPE_OK               0
#define BPE_ERR_ARGS        -1
#define BPE_ERR_NOMEM       -2
#define BPE_ERR_OVERFLOW    -3 /* caller's chunk ids buffer filled; rows_done rows committed */
#define BPE_ERR_FALLBACK_CAP -4 /* caller's fallback_rows array smaller than n_fallback */

/* ---- Whole-row fallback reasons ---- */
#define BPE_FB_NONE          0u
#define BPE_FB_NFC_UNSAFE    1u /* row contains an NFC_UNSAFE code point (when has_nfc != 0) */
#define BPE_FB_INVALID_UTF8  2u /* invalid RFC 3629 UTF-8; caller must decode/raise */
#define BPE_FB_ADDED_TOKEN   3u /* fallback-mode added token or encode_special_tokens hit */
#define BPE_FB_WORD_TOO_LONG 4u /* single pre-token exceeds int32 symbol/queue bound */

/* ---- Pre-scan bitmask flags (exposed for AVX2 vs scalar parity testing) ---- */
#define BPE_SCAN_NON_ASCII   (1u << 0)
#define BPE_SCAN_HAS_LT      (1u << 1)

/* Input UTF-8 string slice (pointer + byte length). */
typedef struct {
    const uint8_t *ptr;
    int64_t        len;
} bpe_str_t;

/* Per-call encoding options (truncation, EOS suffix, special-token splitting). */
typedef struct {
    const int32_t *eos;                  /* optional EOS token ids appended to non-empty rows */
    int64_t        n_eos;                /* count of EOS ids (>= 0) */
    int64_t        cap;                  /* Python ids[:cap] slice bound (negative supported) */
    int32_t        has_cap;              /* 0 = untruncated, 1 = apply cap */
    int32_t        encode_special_tokens;/* 0 = match special added tokens (default), 1 = split */
} bpe_encode_opts_t;

/* Per-chunk caller-provided output buffers (written directly with zero gather copy).
 *
 * Caller sets:
 *   row_begin, row_end   : half-open range [row_begin, row_end) into `rows[]`
 *   ids, ids_cap         : destination int32 token id buffer (clamped to <= INT32_MAX)
 *   offsets              : destination Arrow int32 offsets buffer, len >= (row_end - row_begin + 1)
 *   fallback_rows        : destination row-index array for whole-row Rust fallbacks (may be NULL if fallback_cap == 0)
 *   fallback_reasons     : optional parallel uint8 reason array (may be NULL)
 *   fallback_cap         : capacity of fallback_rows (and fallback_reasons if non-NULL)
 *
 * Encode writes:
 *   offsets[0] = 0; for k in [0, rows_done), row r = row_begin + k occupies
 *   ids[offsets[k] .. offsets[k+1]]. Fallback rows and empty rows leave offsets[k+1] == offsets[k].
 *   When n_fallback == 0 && n_empty == 0 && status == BPE_OK, (offsets, ids[:ids_len]) wraps
 *   directly as a zero-copy Arrow pa.ListArray<int32>.
 */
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
} bpe_chunk_out_t;

typedef struct bpe_model  bpe_model_t;
typedef struct bpe_worker bpe_worker_t;

/* Build immutable shared tables once at load.
 *
 * byte_ids[256]      : token id for each raw byte 0..255 (via GPT-2 ByteLevel alphabet).
 * merge_{left,right,out}[n_merges] : merges in rank order; duplicate (left,right) keeps last rank.
 * added_*            : n_added added tokens; content bytes concatenated with n_added+1 offsets,
 *                      token ids, and BPE_ADDED_FLAG_* bitmasks.
 * u16_stage1[4352], u16_stage2[u16_n_blocks * 256] : 2-stage Unicode 16.0 table (copied internally;
 *                      validated so every stage1 index < u16_n_blocks).
 * has_nfc            : 1 if tokenizer has NFC normalizer (enables NFC_UNSAFE whole-row fallback),
 *                      0 if tokenizer has no normalizer.
 */
bpe_model_t *bpe_model_create(
    const int32_t *byte_ids,
    const int32_t *merge_left,
    const int32_t *merge_right,
    const int32_t *merge_out,
    int64_t        n_merges,
    const uint8_t *added_bytes,
    const int32_t *added_offsets,
    const int32_t *added_ids,
    const uint8_t *added_flags,
    int32_t        n_added,
    const uint8_t *u16_stage1,
    const uint8_t *u16_stage2,
    uint32_t       u16_n_blocks,
    int32_t        has_nfc
);

/* Populate the shared compact 4 MiB 16-byte VocabSlot table with verified is_self bits.
 * Runs BPE self-verification across n_threads pthreads (or inline if n_threads <= 1).
 * tokens[offsets[k] .. offsets[k+1]] holds the decoded byte sequence of vocab entry k with id ids[k].
 * Returns the number of self-tokens (is_self == 1) stored, or a negative BPE_ERR_* code.
 */
int64_t bpe_model_build_vocab(
    bpe_model_t   *m,
    const uint8_t *tokens,
    const int64_t *offsets,
    const int32_t *ids,
    int64_t        n_tokens,
    int32_t        n_threads
);

void bpe_model_free(bpe_model_t *m);

/* Model diagnostics / test controls. */
int32_t  bpe_model_added_mode(const bpe_model_t *m);
int32_t  bpe_model_uses_avx2(const bpe_model_t *m);
void     bpe_model_set_avx2(bpe_model_t *m, int32_t enable);
uint64_t bpe_model_vocab_table_bytes(const bpe_model_t *m);
uint64_t bpe_model_merge_table_bytes(const bpe_model_t *m);

/* Per-thread worker scratch (64-byte aligned 128 KiB direct-mapped L1 inline cache + merge buffers). */
bpe_worker_t *bpe_worker_create(void);
void          bpe_worker_reset_cache(bpe_worker_t *w);
void          bpe_worker_free(bpe_worker_t *w);

/* Encode a single row range [out->row_begin, out->row_end) on the calling thread.
 * Returns out->status (BPE_OK or negative BPE_ERR_*).
 */
int32_t bpe_encode_range(
    const bpe_model_t       *m,
    bpe_worker_t            *w,
    const bpe_str_t         *rows,
    const bpe_encode_opts_t *opts,
    bpe_chunk_out_t         *out
);

/* Encode n_chunks caller-specified row ranges across up to n_threads pthreads (calling thread is
 * worker 0). If workers != NULL, caller supplies an array of at least min(n_threads, n_chunks)
 * persistent bpe_worker_t* (keeping 128 KiB caches warm across calls); if workers == NULL, temporary
 * workers are created and freed for this call.
 * Returns BPE_OK if every chunk finished with BPE_OK, else the first negative error status.
 */
int32_t bpe_encode_chunks(
    const bpe_model_t       *m,
    bpe_worker_t *const     *workers,
    int32_t                  n_threads,
    const bpe_str_t         *rows,
    const bpe_encode_opts_t *opts,
    bpe_chunk_out_t         *chunks,
    int32_t                  n_chunks
);

/* Utility: populate bpe_str_t[n_rows] from Arrow string column (data, starts, ends). */
void bpe_build_str_views(
    const uint8_t *data,
    const int64_t *starts,
    const int64_t *ends,
    int64_t        n_rows,
    bpe_str_t     *out_rows
);

/* Pre-scan helpers (exposed for direct AVX2 vs scalar parity testing). */
uint32_t bpe_scan_ascii_lt_scalar(const uint8_t *p, int64_t n);
uint32_t bpe_scan_ascii_lt_dispatch(const bpe_model_t *m, const uint8_t *p, int64_t n);

#ifdef __cplusplus
}
#endif

#endif /* HALO_BYTE_LEVEL_BPE_H */

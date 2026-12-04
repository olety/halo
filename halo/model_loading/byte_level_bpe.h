/* byte_level_bpe.h — byte-level BPE with a regex Split pre-tokenizer over Unicode 16.0 character classes (C11).
 *
 * The API of byte_level_bpe.c: a model built once from a tokenizer's byte table, merges, added tokens and vocabulary,
 * per-thread workers, and the encode of row ranges into caller-owned buffers; rows it cannot prove it reproduces are
 * listed, with a reason, for the caller to encode another way.
 */
#ifndef HALO_BYTE_LEVEL_BPE_H
#define HALO_BYTE_LEVEL_BPE_H

#include <stddef.h>

/* The fixed-width types from the compiler's predefined macros (GCC and Clang): <stdint.h> pulls about fifteen of the C
 * library's headers into each of byte_level_bpe.c's units, which compile at once at the start of a bake. */
typedef __INT8_TYPE__ int8_t;
typedef __UINT8_TYPE__ uint8_t;
typedef __INT16_TYPE__ int16_t;
typedef __UINT16_TYPE__ uint16_t;
typedef __INT32_TYPE__ int32_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __INT64_TYPE__ int64_t;
typedef __UINT64_TYPE__ uint64_t;
#ifndef INT32_MAX
#define INT32_MAX __INT32_MAX__
#endif
#ifndef UINT16_MAX
#define UINT16_MAX __UINT16_MAX__
#endif
#ifndef UINT32_MAX
#define UINT32_MAX __UINT32_MAX__
#endif
#ifndef UINT64_MAX
#define UINT64_MAX __UINT64_MAX__
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Supported ByteLevel pre-tokenizer split patterns ---- */
#define BPE_PATTERN_QWEN2   0 /* Qwen2/Qwen3: (?i:'s|...)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|... */
#define BPE_PATTERN_O200K   1 /* O200K (gpt-oss, Inkling, Muse): Lu/Lt/Ll/Lm/Lo/M + (?i:'s|...)? + \p{N}{1,3} + [\r\n/]* */
#define BPE_PATTERN_TEKKEN  2 /* Tekken v15 (Mistral-Small-4, Nemotron-3.5): O200K letters/marks, no contractions, \p{N} */
/* A build with -DBPE_FAMILY_QWEN2=0 or -DBPE_FAMILY_CASED=0 leaves that family's lexers out (QWEN2; O200K and
 * TEKKEN); bpe_model_create_ex then returns NULL for its patterns. */

/* ---- Unicode 2-stage table encoding: Qwen2 (5 classes, gen_qwen2_tables.py) ---- */
#define BPE_CLS_OTHER       0u    /* [^\s\p{L}\p{N}] */
#define BPE_CLS_LETTER      1u    /* \p{L}: Lu|Ll|Lt|Lm|Lo */
#define BPE_CLS_NUMBER      2u    /* \p{N}: Nd|Nl|No */
#define BPE_CLS_SPACE       3u    /* \s \ [\r\n]: White_Space excluding \r, \n */
#define BPE_CLS_NEWLINE     4u    /* [\r\n]: U+000A, U+000D only */

/* ---- Unicode 2-stage table encoding: O200K / Tekken (8 classes, gen_o200k_tables.py / gen_tekken_tables.py) ---- */
#define BPE_O_OTHER         0u    /* not L, M, N, s */
#define BPE_O_UPPER         1u    /* \p{Lu}|\p{Lt} */
#define BPE_O_LOWER         2u    /* \p{Ll} */
#define BPE_O_CASELESS      3u    /* \p{Lm}|\p{Lo} */
#define BPE_O_MARK          4u    /* \p{M}: Mn|Mc|Me */
#define BPE_O_NUMBER        5u    /* \p{N}: Nd|Nl|No */
#define BPE_O_SPACE         6u    /* \s \ [\r\n] */
#define BPE_O_NEWLINE       7u    /* [\r\n] */

#define BPE_CLS_MASK        0x07u
#define BPE_FLAG_NFC_UNSAFE 0x80u /* bit 7: not provably NFC-invariant in arbitrary context */

#define BPE_U16_BLOCK_SHIFT 8u
#define BPE_U16_BLOCK_SIZE  256u
#define BPE_U16_STAGE1_SIZE 4352u /* 0x110000 >> 8 */

/* ---- Cache geometry ---- */
#define BPE_L1_CACHE_BITS   13u
#define BPE_L1_CACHE_SLOTS  (1u << BPE_L1_CACHE_BITS) /* 8192 slots x 16 B = 128 KiB */

/* ---- Added-token per-entry flags (passed to bpe_model_create / bpe_model_create_ex) ---- */
#define BPE_ADDED_FLAG_SPECIAL     (1u << 0)
#define BPE_ADDED_FLAG_NORMALIZED  (1u << 1)
#define BPE_ADDED_FLAG_LSTRIP      (1u << 2)
#define BPE_ADDED_FLAG_RSTRIP      (1u << 3)
#define BPE_ADDED_FLAG_SINGLE_WORD (1u << 4)

/* ---- Added-token handling modes (selected automatically at load) ---- */
#define BPE_ADDED_MODE_NONE         0 /* no added tokens */
#define BPE_ADDED_MODE_OTHER_INLINE 1 /* all non-empty added tokens are plain ASCII starting with CLS_OTHER \ {'\'','/'} */
#define BPE_ADDED_MODE_LT_INLINE    BPE_ADDED_MODE_OTHER_INLINE /* alias of the Qwen2-only API */
#define BPE_ADDED_MODE_FALLBACK     2 /* tokenizer breaks plain-ASCII CLS_OTHER inline assumption */

/* ---- Status / error codes ---- */
#define BPE_OK               0
#define BPE_ERR_ARGS        -1
#define BPE_ERR_NOMEM       -2
#define BPE_ERR_OVERFLOW    -3 /* caller's chunk ids buffer filled; rows_done rows committed */
#define BPE_ERR_FALLBACK_CAP -4 /* caller's fallback_rows array smaller than n_fallback */

/* ---- Whole-row fallback reasons ---- */
/* NFC check table entry (bpe_model_attach_nfc_check): the rank of the code point's canonical combining class among the
 * distinct classes in bits 0-5; in bit 6 whether its NFC_Quick_Check is Maybe (it may compose with the starter before
 * it); in bit 7 whether its NFC_Quick_Check is No, its decomposition starts with a code point that is not Yes or with a
 * non-starter, or Unicode 16.0.0 leaves it unassigned. */
#define BPE_NFC_CHECK_CLASS 0x3Fu
#define BPE_NFC_CHECK_MAYBE 0x40u
#define BPE_NFC_CHECK_FAIL  0x80u

#define BPE_FB_NONE          0u
#define BPE_FB_NFC_UNSAFE    1u /* row contains an NFC_UNSAFE code point (when has_nfc != 0) */
#define BPE_FB_INVALID_UTF8  2u /* invalid RFC 3629 UTF-8; caller must decode/raise */
#define BPE_FB_ADDED_TOKEN   3u /* fallback-mode added token or encode_special_tokens hit */
#define BPE_FB_WORD_TOO_LONG 4u /* single pre-token exceeds int32 symbol/queue bound */

/* ---- Pre-scan bitmask flags (exposed for AVX2 vs scalar parity testing) ---- */
#define BPE_SCAN_NON_ASCII   (1u << 0)
#define BPE_SCAN_HAS_TRIGGER (1u << 1)
#define BPE_SCAN_HAS_LT      BPE_SCAN_HAS_TRIGGER /* alias of the Qwen2-only API */

/* Input UTF-8 string slice (pointer + byte length). */
typedef struct {
    const uint8_t *ptr;
    int64_t        len;
} bpe_str_t;

/* Per-call encoding options (truncation, EOS suffix, special-token splitting). */
typedef struct {
    const int32_t *eos;                   /* optional EOS token ids appended to non-empty rows */
    int64_t        n_eos;                 /* count of EOS ids (>= 0) */
    int64_t        cap;                   /* Python ids[:cap] slice bound (negative supported) */
    int32_t        has_cap;               /* 0 = untruncated, 1 = apply cap */
    int32_t        encode_special_tokens; /* 0 = match special added tokens (default), 1 = split */
    int32_t        text_is_nfc;           /* 1: every row is NFC-normalized already; no NFC_UNSAFE fallback */
    int32_t        use_word_cache;        /* 1: bpe_encode_chunks' threads share one cache of long-word merges */
} bpe_encode_opts_t;

/* Per-chunk caller-provided output buffers (written directly with zero gather copy). */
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

/* Build immutable shared tables once at load for any supported ByteLevel split pattern.
 *
 * pattern       : BPE_PATTERN_QWEN2, BPE_PATTERN_O200K, or BPE_PATTERN_TEKKEN.
 * ignore_merges : 0 = verify is_self (BPE(piece) == [id]) in bpe_model_build_vocab;
 *                 1 = whole-piece vocab hit wins before any merge (tokenizers ignore_merges=true).
 * u16_stage1/2  : 2-stage Unicode table matching `pattern` (validated on key ASCII/Unicode probes).
 * has_nfc       : 1 if tokenizer has NFC normalizer (enables NFC_UNSAFE whole-row fallback), else 0.
 */
bpe_model_t *bpe_model_create_ex(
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
    int32_t        has_nfc,
    int32_t        pattern,
    int32_t        ignore_merges
);

/* The Qwen2-only constructor (pattern = BPE_PATTERN_QWEN2, ignore_merges = 0). */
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

/* Populate the shared compact 16-byte VocabSlot table.
 * IMPORTANT: Caller must supply ONLY vocab entries whose characters all belong to GPT-2's 256-char
 * ByteLevel alphabet (decoded to raw bytes without '?' replacement). When ignore_merges=0, runs
 * parallel BPE self-verification across n_threads pthreads; when ignore_merges=1, marks every
 * multi-byte entry as a direct whole-piece hit without running BPE merges.
 * Returns the number of whole-piece tokens stored with IS_SELF=1, or a negative BPE_ERR_* code.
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

/* Copy the NFC check table (two stages shaped as u16_stage1/2), the primary composites' pairs whose second code
 * point is MAYBE (first << 21 | second, strictly increasing) and, per starter whose canonical decomposition holds
 * non-starters, the highest class rank among them (cp << 8 | rank, strictly increasing by cp) into the model: a row
 * left for an NFC_UNSAFE code point that the check proves NFC is then lexed as it is. Returns BPE_OK, BPE_ERR_ARGS or
 * BPE_ERR_NOMEM. */
int32_t bpe_model_attach_nfc_check(
    bpe_model_t *m, const uint8_t *stage1, const uint8_t *stage2, uint32_t n_blocks, const uint64_t *pairs,
    uint32_t n_pairs, const uint32_t *starters, uint32_t n_starters
);

/* Model diagnostics / test controls. */
int32_t  bpe_model_pattern(const bpe_model_t *m);
int32_t  bpe_model_ignore_merges(const bpe_model_t *m);
int32_t  bpe_model_added_mode(const bpe_model_t *m);
int32_t  bpe_model_uses_avx2(const bpe_model_t *m);
void     bpe_model_set_avx2(bpe_model_t *m, int32_t enable);
uint64_t bpe_model_vocab_table_bytes(const bpe_model_t *m);
uint64_t bpe_model_merge_table_bytes(const bpe_model_t *m);

/* Per-thread worker scratch (64-byte aligned 128 KiB direct-mapped L1 inline cache + merge buffers). */
bpe_worker_t *bpe_worker_create(void);
void          bpe_worker_reset_cache(bpe_worker_t *w);
void          bpe_worker_free(bpe_worker_t *w);

/* Encode a single row range [out->row_begin, out->row_end) on the calling thread. */
int32_t bpe_encode_range(
    const bpe_model_t       *m,
    bpe_worker_t            *w,
    const bpe_str_t         *rows,
    const bpe_encode_opts_t *opts,
    bpe_chunk_out_t         *out
);

/* Encode n_chunks caller-specified row ranges across up to n_threads pthreads. */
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

/* Pre-scan helpers (exposed for direct AVX2 vs scalar parity testing across 0/1/2 trigger bytes). */
uint32_t bpe_scan_ascii_lt_scalar(const uint8_t *p, int64_t n);
uint32_t bpe_scan_ascii_triggers_scalar(const bpe_model_t *m, const uint8_t *p, int64_t n);
uint32_t bpe_scan_ascii_lt_dispatch(const bpe_model_t *m, const uint8_t *p, int64_t n);

#ifdef __cplusplus
}
#endif

#endif /* HALO_BYTE_LEVEL_BPE_H */

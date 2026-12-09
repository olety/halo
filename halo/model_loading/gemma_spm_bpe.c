/* What: Exact SentencePiece-style BPE encoder core (C11) for google/gemma-4-26B-A4B-it.
 * Why: Implements Gemma 4's Replace(" "->"▁") normalizer, unsplit BPE with byte_fallback (<0xNN>),
 *      and LeftmostLongest added-token trie in native C, accelerated by provably exact 128x128
 *      ASCII pair-barrier cuts, non-ASCII boundary flags, a branchless SSE2 fast-lower clique
 *      scanner, compact 8-byte merge lookups, linear short merges, and L2-resident per-thread
 *      inline caches with zero approximation.
 * Invariant: Output token IDs are bit-identical to tokenizers 0.23.1's encode_batch_fast
 *            (add_special_tokens=False) for every non-fallback row. Pair-barrier cuts fire ONLY
 *            when the exact edge-byte fixpoint over the deduplicated live MergeMap proves no
 *            merge can ever cross the boundary, so Word::merge_all produces identical merges and
 *            tie-breaks. Invalid RFC 3629 UTF-8 rewinds cleanly and sets GEMMA_FB_INVALID_UTF8.
 */
#define _POSIX_C_SOURCE 200809L

#include "gemma_spm_bpe.h"

#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
typedef char gemma_v32c __attribute__((vector_size(32)));
typedef char gemma_v16c __attribute__((vector_size(16)));
typedef signed char gemma_v16sc __attribute__((vector_size(16)));
#define GEMMA_HAVE_X86_AVX2_TARGET 1
#define GEMMA_HAVE_X86_SSE2 1
#else
#define GEMMA_HAVE_X86_AVX2_TARGET 0
#define GEMMA_HAVE_X86_SSE2 0
#endif

/* The file compiles whole, or as units compiled at once and linked (GEMMA_UNITS, one bit per unit): 1 the encode
 * path, 2 the chunk dispatcher and its workers, 3 the model build and its accessors, 4 the vocabulary's self-check.
 * The functions a unit calls in another are hidden, not static, in a unit build; the whole file is as before. */
#ifndef GEMMA_UNITS
#define GEMMA_UNITS 0
#endif
#define GEMMA_UNIT_HOLDS(u) (GEMMA_UNITS == 0 || ((GEMMA_UNITS >> (u)) & 1))
#if GEMMA_UNITS == 0
#define GEMMA_CROSS_UNIT static
#else
#define GEMMA_CROSS_UNIT __attribute__((visibility("hidden")))
#endif

/* ---- 128 KiB L1 (2..8 B) + 64 KiB L2 (9..16 B) per-thread direct-mapped inline caches ---- */
#define GEMMA_L1_CACHE_MASK  (GEMMA_L1_CACHE_SLOTS - 1u)
#define GEMMA_L1_KEY_MAX     8
#define GEMMA_L1_TOK_MAX     3

#define GEMMA_L1_LEN_MASK    0x0FULL
#define GEMMA_L1_NTOK_SHIFT  4
#define GEMMA_L1_NTOK_MASK   0x03ULL
#define GEMMA_L1_TOK0_SHIFT  6
#define GEMMA_L1_TOK1_SHIFT  26
#define GEMMA_L1_TOK2_SHIFT  46
#define GEMMA_L1_TOK20_MASK  0xFFFFFULL
#define GEMMA_L1_TOK18_MASK  0x3FFFFULL

#define GEMMA_L2_CACHE_MASK  (GEMMA_L2_CACHE_SLOTS - 1u)
#define GEMMA_L2_KEY_MAX     16

typedef struct {
    uint64_t packed_key;
    uint64_t payload;
} gemma_l1_slot_t;

typedef struct {
    uint64_t key0;
    uint64_t key1;
    int32_t  toks[3];
    uint8_t  len; /* 0: empty slot */
    uint8_t  ntok;
    uint16_t pad;
} gemma_l2_slot_t;

_Static_assert(sizeof(gemma_l1_slot_t) == 16, "gemma_l1_slot_t must be 16 bytes");
_Static_assert(sizeof(gemma_l1_slot_t) * GEMMA_L1_CACHE_SLOTS == 131072, "L1 cache must be 128 KiB");
_Static_assert(sizeof(gemma_l2_slot_t) == 32, "gemma_l2_slot_t must be 32 bytes");
_Static_assert(sizeof(gemma_l2_slot_t) * GEMMA_L2_CACHE_SLOTS == 65536, "L2 cache must be 64 KiB");

/* ---- Legacy per-thread 32 B piece cache (used only when HALO_GEMMA_PAIR_BARRIERS=0) ---- */
#define GEMMA_PIECE_CACHE_BITS  14u
#define GEMMA_PIECE_CACHE_SLOTS (1u << GEMMA_PIECE_CACHE_BITS)
#define GEMMA_PIECE_KEY_MAX     32
#define GEMMA_PIECE_TOK_MAX     14
#define GEMMA_CAPTURE_TOK_MAX   GEMMA_PIECE_TOK_MAX

typedef struct {
    uint64_t hash;
    uint8_t  len; /* 0: empty slot */
    uint8_t  ntok;
    uint8_t  key[GEMMA_PIECE_KEY_MAX];
    int32_t  toks[GEMMA_PIECE_TOK_MAX];
} gemma_piece_slot_t;

/* ---- Shared compact 16-byte ASCII VocabSlot table (verified IS_SELF entries only) ---- */
#define GEMMA_VOCAB_LEN_MASK     0xFFFFu
#define GEMMA_VOCAB_META_IS_SELF (1u << 16)
#define GEMMA_VOCAB_MAX_KEY_LEN  65535

typedef struct {
    union {
        uint64_t inline_bytes;
        struct {
            uint32_t arena_off;
            uint32_t hash32;
        } ext;
    } u;
    uint32_t id;
    uint32_t meta;
} gemma_vocab_slot_t;

_Static_assert(sizeof(gemma_vocab_slot_t) == 16, "gemma_vocab_slot_t must be 16 bytes");

/* ---- Single-codepoint non-ASCII vocab hash table (cp >= 0x80 -> token ID) ---- */
typedef struct {
    uint32_t cp; /* 0 = empty slot */
    int32_t  id;
} gemma_char_slot_t;

/* ---- Merge hash tables & BPE Word::merge_all structures ---- */
#define GEMMA_LINEAR_MERGE_MAX 32
#define GEMMA_STACK_MERGE_MAX  128
#define GEMMA_MAX_SEG_SYMS     (INT32_MAX / 4)
#define GEMMA_MAX_BARRIER_ID   4000000
#define GEMMA_COMPACT_MAX_ID   ((1 << 20) - 2)
#define GEMMA_COMPACT_MAX_RK   ((1 << 24) - 2)

/* Exact per-symbol barrier-cut flags in m->sym_flags[sym]. */
#define GEMMA_SYM_RA_SP         (1u << 0) /* sym in RightAnc(DirectLeft(LC(sp_id))) */
#define GEMMA_SYM_RA_NL         (1u << 1) /* sym in RightAnc(DirectLeft(LC(nl_id))) */
#define GEMMA_SYM_LA_TO_ASCII   (1u << 2) /* sym can reach left operand of a merge whose right starts with ASCII */
#define GEMMA_SYM_RA_FROM_ASCII (1u << 3) /* sym can reach right operand of a merge whose left ends with ASCII */

typedef struct {
    uint64_t key; /* ((uint64_t)(uint32_t)left << 32) | (uint32_t)right; UINT64_MAX = empty */
    int32_t  rank;
    int32_t  merged;
} gemma_merge_entry_t;

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
    int32_t len;
} gemma_symbol_t;

typedef struct {
    int32_t rank;
    int32_t pos;
    int32_t merged;
} gemma_queued_merge_t;

typedef struct {
    gemma_symbol_t       *symbols;
    int64_t               symbols_cap;
    gemma_queued_merge_t *queue;
    int64_t               queue_cap;
} gemma_merge_scratch_t;

/* ---- Added-token descriptor & compact flat sorted-edge UTF-8 trie ---- */
typedef struct {
    int32_t offset;
    int32_t len;
    int32_t id;
    uint8_t flags;
} gemma_added_entry_t;

typedef struct {
    int32_t  match_id;
    uint32_t edge_start;
    uint16_t edge_count;
    uint8_t  match_flags;
    uint8_t  pad;
} gemma_trie_node_t;

typedef struct {
    uint8_t  ch;
    uint8_t  pad[3];
    uint32_t next_node;
} gemma_trie_edge_t;

/* ---- Immutable shared model ---- */
struct gemma_model {
    int32_t              byte_fb_ids[256];
    int32_t              ascii_init_id[128]; /* ' ' -> sp_id; else ascii_char_ids[b] or byte_fb_ids[b] */
    int32_t              sp_id;
    int32_t              nl_id;              /* >= 0 if '\n' barrier enabled (matches ascii_init_id['\n']), else -1 */
    int32_t              use_avx2;
    int32_t              use_barrier_cuts;
    int32_t              added_mode;

    /* Single-codepoint non-ASCII vocab map. */
    gemma_char_slot_t   *char_vocab;
    uint64_t             char_mask;

    /* Live deduplicated MergeMap: compact 8-byte table + merge_out[rank], or wide 16-byte fallback. */
    uint64_t            *cmerges;
    int32_t             *merge_out;
    gemma_merge_entry_t *merges;
    uint64_t             merge_mask;

    /* Exact barrier-cut tables computed from deduplicated live merges. */
    uint8_t             *sym_flags;
    int64_t              ra_bits;            /* max_token_id + 1 */
    int64_t              ra_sp_count;
    int64_t              ra_nl_count;
    uint8_t              ascii_can_merge[128 * 128];
    uint8_t              ascii_starts_fast_lower[128]; /* 1 iff can_merge[c][b]==1 for all b in {'a'..'z'}\{'q'} */
    uint8_t              ascii_can_precede_sp[128];
    uint8_t              ascii_can_precede_nl[128];

    /* Shared compact ASCII-piece VocabSlot table (verified IS_SELF entries only). */
    gemma_vocab_slot_t  *vocab;
    uint64_t             vocab_mask;
    uint8_t             *vocab_arena;
    uint64_t             vocab_arena_size;

    /* Added-token state & trie. */
    uint8_t             *added_bytes;
    gemma_added_entry_t *added_entries;
    int32_t              n_added;
    int32_t              added_has_normalized;
    gemma_trie_node_t   *trie_nodes;
    gemma_trie_edge_t   *trie_edges;
    uint32_t             trie_n_nodes;
    uint32_t             trie_n_edges;
    uint8_t              added_first[256];
    uint8_t              added_trig[2];
    int32_t              added_n_triggers;
    int32_t              added_single_first;
};

/* ---- Per-thread worker scratch (64-byte aligned, 192 KiB L1+L2 inline) ---- */
struct gemma_worker {
    gemma_l1_slot_t        cache[GEMMA_L1_CACHE_SLOTS];   /* 128 KiB direct-mapped L1 inline cache (2..8 B) */
    gemma_l2_slot_t        cache16[GEMMA_L2_CACHE_SLOTS]; /*  64 KiB direct-mapped L2 inline cache (9..16 B) */
    gemma_piece_slot_t    *pieces;                        /* lazy-allocated only when use_pair_barriers == 0 */
    gemma_merge_scratch_t  scratch;
    int32_t               *seg_syms;
    int64_t                seg_syms_cap;
};

typedef struct {
    int32_t *ids;
    int64_t  ids_cap;
    int64_t  row_start;
    int64_t  write_pos;
    int64_t  uncut_len;
    int64_t  cap;
    int32_t  has_cap;
    int32_t  err;
} gemma_row_sink_t;

static const uint64_t GEMMA_LEN_MASK[9] = {
    0x0000000000000000ULL,
    0x00000000000000FFULL,
    0x000000000000FFFFULL,
    0x0000000000FFFFFFULL,
    0x00000000FFFFFFFFULL,
    0x000000FFFFFFFFFFULL,
    0x0000FFFFFFFFFFFFULL,
    0x00FFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL,
};

#define GEMMA_SCAN_NON_ASCII   (1u << 0)
#define GEMMA_SCAN_HAS_TRIGGER (1u << 1)

/* ---- Hashing & safe key loading ---- */

static inline uint64_t gemma_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t gemma_hash_u64(uint64_t key, uint32_t len) {
    return gemma_mix64(key ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL));
}

static inline uint64_t gemma_hash_u128(uint64_t k0, uint64_t k1, uint32_t len) {
    return gemma_mix64(k0 ^ gemma_mix64(k1 ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL)));
}

static inline uint64_t gemma_hash_bytes_long(const uint8_t *p, int64_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        h = (h ^ v) * 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 30;
    }
    if (i < n) {
        uint64_t v = 0;
        memcpy(&v, p + i, (size_t)(n - i));
        h ^= v;
    }
    return gemma_mix64(h);
}

static inline uint64_t gemma_load_key8(const uint8_t *p, int64_t n, const uint8_t *buf_end) {
    uint64_t v = 0;
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    for (int64_t i = 0; i < n; i++) v |= (uint64_t)p[i] << (8 * i);
    (void)buf_end;
    return v;
#else
    if (__builtin_expect(buf_end - p >= 8, 1)) {
        memcpy(&v, p, 8);
        return v & GEMMA_LEN_MASK[n];
    }
    memcpy(&v, p, (size_t)n);
    return v;
#endif
}

static inline uint8_t gemma_sym_flag(const gemma_model_t *m, int32_t sym) {
    if (!m->sym_flags || sym < 0 || (int64_t)sym >= m->ra_bits) return 0xFFu;
    return m->sym_flags[sym];
}

static inline int32_t gemma_find_char_vocab(const gemma_model_t *m, uint32_t cp) {
    if (!m->char_vocab) return -1;
    uint64_t mask = m->char_mask;
    const gemma_char_slot_t *tbl = m->char_vocab;
    for (uint64_t h = gemma_mix64((uint64_t)cp) & mask;; h = (h + 1u) & mask) {
        uint32_t k = tbl[h].cp;
        if (k == cp) return tbl[h].id;
        if (k == 0u) return -1;
    }
}

#if GEMMA_UNIT_HOLDS(1)
/* ---- Runtime-dispatched AVX2 ASCII + 0/1/2-trigger pre-scan ---- */

static uint32_t gemma_scan_0_scalar(const uint8_t *p, int64_t n) {
    uint64_t high_or = 0;
    const uint64_t hi_bit = 0x8080808080808080ULL;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        high_or |= v;
    }
    uint32_t flags = ((high_or & hi_bit) != 0) ? GEMMA_SCAN_NON_ASCII : 0u;
    for (; i < n; i++) {
        if (p[i] >= 0x80u) flags |= GEMMA_SCAN_NON_ASCII;
    }
    return flags;
}

static uint32_t gemma_scan_1_scalar(const uint8_t *p, int64_t n, uint8_t t0) {
    uint64_t high_or = 0, trig_or = 0;
    const uint64_t pat0   = 0x0101010101010101ULL * (uint64_t)t0;
    const uint64_t lo_one = 0x0101010101010101ULL;
    const uint64_t hi_bit = 0x8080808080808080ULL;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        high_or |= v;
        uint64_t x = v ^ pat0;
        trig_or |= (x - lo_one) & ~x & hi_bit;
    }
    uint32_t flags = 0;
    if ((high_or & hi_bit) != 0) flags |= GEMMA_SCAN_NON_ASCII;
    if (trig_or != 0)            flags |= GEMMA_SCAN_HAS_TRIGGER;
    for (; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u) flags |= GEMMA_SCAN_NON_ASCII;
        if (b == t0)    flags |= GEMMA_SCAN_HAS_TRIGGER;
    }
    return flags;
}

static uint32_t gemma_scan_2_scalar(const uint8_t *p, int64_t n, uint8_t t0, uint8_t t1) {
    uint64_t high_or = 0, trig_or = 0;
    const uint64_t pat0   = 0x0101010101010101ULL * (uint64_t)t0;
    const uint64_t pat1   = 0x0101010101010101ULL * (uint64_t)t1;
    const uint64_t lo_one = 0x0101010101010101ULL;
    const uint64_t hi_bit = 0x8080808080808080ULL;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        high_or |= v;
        uint64_t x0 = v ^ pat0, x1 = v ^ pat1;
        trig_or |= ((x0 - lo_one) & ~x0 & hi_bit) | ((x1 - lo_one) & ~x1 & hi_bit);
    }
    uint32_t flags = 0;
    if ((high_or & hi_bit) != 0) flags |= GEMMA_SCAN_NON_ASCII;
    if (trig_or != 0)            flags |= GEMMA_SCAN_HAS_TRIGGER;
    for (; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u)         flags |= GEMMA_SCAN_NON_ASCII;
        if (b == t0 || b == t1) flags |= GEMMA_SCAN_HAS_TRIGGER;
    }
    return flags;
}

#if GEMMA_HAVE_X86_AVX2_TARGET
__attribute__((target("avx2")))
static uint32_t gemma_scan_0_avx2(const uint8_t *p, int64_t n) {
    gemma_v32c high_or = {0};
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        gemma_v32c v;
        memcpy(&v, p + i, 32);
        high_or |= v;
    }
    uint32_t flags = (__builtin_ia32_pmovmskb256(high_or) != 0) ? GEMMA_SCAN_NON_ASCII : 0u;
    for (; i < n; i++) {
        if (p[i] >= 0x80u) flags |= GEMMA_SCAN_NON_ASCII;
    }
    return flags;
}

__attribute__((target("avx2")))
static uint32_t gemma_scan_1_avx2(const uint8_t *p, int64_t n, uint8_t t0) {
    gemma_v32c high_or = {0}, trig_or = {0};
    char c0 = (char)t0;
    const gemma_v32c v0 = {
        c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,
        c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0
    };
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        gemma_v32c v;
        memcpy(&v, p + i, 32);
        high_or |= v;
        trig_or |= (gemma_v32c)(v == v0);
    }
    uint32_t flags = 0;
    if (__builtin_ia32_pmovmskb256(high_or) != 0) flags |= GEMMA_SCAN_NON_ASCII;
    if (__builtin_ia32_pmovmskb256(trig_or) != 0) flags |= GEMMA_SCAN_HAS_TRIGGER;
    for (; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u) flags |= GEMMA_SCAN_NON_ASCII;
        if (b == t0)    flags |= GEMMA_SCAN_HAS_TRIGGER;
    }
    return flags;
}

__attribute__((target("avx2")))
static uint32_t gemma_scan_2_avx2(const uint8_t *p, int64_t n, uint8_t t0, uint8_t t1) {
    gemma_v32c high_or = {0}, trig_or = {0};
    char c0 = (char)t0, c1 = (char)t1;
    const gemma_v32c v0 = {
        c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,
        c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0
    };
    const gemma_v32c v1 = {
        c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,
        c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1
    };
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        gemma_v32c v;
        memcpy(&v, p + i, 32);
        high_or |= v;
        trig_or |= (gemma_v32c)(v == v0) | (gemma_v32c)(v == v1);
    }
    uint32_t flags = 0;
    if (__builtin_ia32_pmovmskb256(high_or) != 0) flags |= GEMMA_SCAN_NON_ASCII;
    if (__builtin_ia32_pmovmskb256(trig_or) != 0) flags |= GEMMA_SCAN_HAS_TRIGGER;
    for (; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u)         flags |= GEMMA_SCAN_NON_ASCII;
        if (b == t0 || b == t1) flags |= GEMMA_SCAN_HAS_TRIGGER;
    }
    return flags;
}
#endif

static uint32_t gemma_scan_dispatch(const gemma_model_t *m, const uint8_t *p, int64_t n) {
    if (m->added_mode != GEMMA_ADDED_MODE_INLINE || m->added_n_triggers == 0) {
#if GEMMA_HAVE_X86_AVX2_TARGET
        if (m->use_avx2 && n >= 32) return gemma_scan_0_avx2(p, n);
#endif
        return gemma_scan_0_scalar(p, n);
    }
    if (m->added_n_triggers == 1) {
#if GEMMA_HAVE_X86_AVX2_TARGET
        if (m->use_avx2 && n >= 32) return gemma_scan_1_avx2(p, n, m->added_trig[0]);
#endif
        return gemma_scan_1_scalar(p, n, m->added_trig[0]);
    }
    if (m->added_n_triggers == 2) {
#if GEMMA_HAVE_X86_AVX2_TARGET
        if (m->use_avx2 && n >= 32) return gemma_scan_2_avx2(p, n, m->added_trig[0], m->added_trig[1]);
#endif
        return gemma_scan_2_scalar(p, n, m->added_trig[0], m->added_trig[1]);
    }
    uint32_t flags = 0;
    for (int64_t i = 0; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u)        flags |= GEMMA_SCAN_NON_ASCII;
        if (m->added_first[b]) flags |= GEMMA_SCAN_HAS_TRIGGER;
    }
    return flags;
}

/* ---- Direct output sink & cache packing helpers ---- */

static inline int gemma_sink_push1(gemma_row_sink_t *s, int32_t id) {
    int64_t u = s->uncut_len++;
    if (!s->has_cap || s->cap < 0 || u < s->cap) {
        if (__builtin_expect(s->write_pos >= s->ids_cap, 0)) {
            s->err = GEMMA_ERR_OVERFLOW;
            return -1;
        }
        s->ids[s->write_pos++] = id;
    }
    return 0;
}

static inline int gemma_sink_push_small(gemma_row_sink_t *s, const int32_t *toks, int32_t k) {
    if (__builtin_expect(!s->has_cap || s->cap < 0 || s->uncut_len + k <= s->cap, 1)) {
        if (__builtin_expect(s->write_pos + k > s->ids_cap, 0)) {
            s->err = GEMMA_ERR_OVERFLOW;
            return -1;
        }
        int32_t *dst = s->ids + s->write_pos;
        dst[0] = toks[0];
        if (k >= 2) dst[1] = toks[1];
        if (k == 3) dst[2] = toks[2];
        s->write_pos += k;
        s->uncut_len += k;
        return 0;
    }
    for (int32_t i = 0; i < k; i++) {
        if (gemma_sink_push1(s, toks[i]) != 0) return -1;
    }
    return 0;
}

static inline int gemma_sink_push_many(gemma_row_sink_t *s, const int32_t *toks, int32_t k) {
    if (__builtin_expect(!s->has_cap || s->cap < 0 || s->uncut_len + k <= s->cap, 1)) {
        if (__builtin_expect(s->write_pos + k > s->ids_cap, 0)) {
            s->err = GEMMA_ERR_OVERFLOW;
            return -1;
        }
        memcpy(s->ids + s->write_pos, toks, (size_t)k * sizeof(int32_t));
        s->write_pos += k;
        s->uncut_len += k;
        return 0;
    }
    for (int32_t i = 0; i < k; i++) {
        if (gemma_sink_push1(s, toks[i]) != 0) return -1;
    }
    return 0;
}

static inline gemma_piece_slot_t *gemma_piece_slot(gemma_worker_t *w, uint64_t h) {
    return w->pieces ? &w->pieces[(h >> 24) & (GEMMA_PIECE_CACHE_SLOTS - 1u)] : NULL;
}

static inline int gemma_piece_hit(const gemma_piece_slot_t *slot, uint64_t h, const uint8_t *p, int64_t n) {
    return slot && slot->len == (uint8_t)n && slot->hash == h && memcmp(slot->key, p, (size_t)n) == 0;
}

static inline void gemma_piece_store(
    gemma_piece_slot_t *slot, uint64_t h, const uint8_t *p, int64_t n, const int32_t *toks, int32_t ntok
) {
    if (!slot || n < 2 || n > GEMMA_PIECE_KEY_MAX || ntok < 1 || ntok > GEMMA_PIECE_TOK_MAX) return;
    slot->hash = h;
    slot->len  = (uint8_t)n;
    slot->ntok = (uint8_t)ntok;
    memcpy(slot->key, p, (size_t)n);
    memcpy(slot->toks, toks, (size_t)ntok * sizeof(int32_t));
}

static inline int gemma_l1_can_pack(int32_t ntok, const int32_t *toks) {
    if (ntok < 1 || ntok > GEMMA_L1_TOK_MAX) return 0;
    if ((uint32_t)toks[0] > GEMMA_L1_TOK20_MASK) return 0;
    if (ntok >= 2 && (uint32_t)toks[1] > GEMMA_L1_TOK20_MASK) return 0;
    if (ntok == 3 && (uint32_t)toks[2] > GEMMA_L1_TOK18_MASK) return 0;
    return 1;
}

static inline uint64_t gemma_l1_pack(uint32_t len, int32_t ntok, const int32_t *toks) {
    uint64_t p = (uint64_t)len | ((uint64_t)(uint32_t)ntok << GEMMA_L1_NTOK_SHIFT);
    p |= ((uint64_t)(uint32_t)toks[0]) << GEMMA_L1_TOK0_SHIFT;
    if (ntok >= 2) p |= ((uint64_t)(uint32_t)toks[1]) << GEMMA_L1_TOK1_SHIFT;
    if (ntok == 3) p |= ((uint64_t)(uint32_t)toks[2]) << GEMMA_L1_TOK2_SHIFT;
    return p;
}

static inline int gemma_l1_emit(gemma_row_sink_t *sink, uint64_t payload) {
    int32_t ntok = (int32_t)((payload >> GEMMA_L1_NTOK_SHIFT) & GEMMA_L1_NTOK_MASK);
    int32_t toks[3];
    toks[0] = (int32_t)((payload >> GEMMA_L1_TOK0_SHIFT) & GEMMA_L1_TOK20_MASK);
    if (ntok >= 2) toks[1] = (int32_t)((payload >> GEMMA_L1_TOK1_SHIFT) & GEMMA_L1_TOK20_MASK);
    if (ntok == 3) toks[2] = (int32_t)(payload >> GEMMA_L1_TOK2_SHIFT);
    return gemma_sink_push_small(sink, toks, ntok);
}

/* ---- Exact BPE Word::merge_all (compact 8-byte merge lookup + linear short merge + heap fallback) ---- */

static inline int32_t gemma_find_merge(const gemma_model_t *m, int32_t left, int32_t right, int32_t *out_id) {
    if (__builtin_expect(m->cmerges != NULL, 1)) {
        uint64_t mask = m->merge_mask;
        uint64_t key_hi = ((uint64_t)(uint32_t)left << 44) | ((uint64_t)(uint32_t)right << 24);
        const uint64_t *tbl = m->cmerges;
        for (uint64_t h = gemma_mix64(key_hi) & mask;; h = (h + 1u) & mask) {
            uint64_t v = tbl[h];
            if ((v & 0xFFFFFFFFFF000000ULL) == key_hi) {
                int32_t rk = (int32_t)(v & 0xFFFFFFULL);
                if (out_id) *out_id = m->merge_out[rk];
                return rk;
            }
            if (v == UINT64_MAX) return INT32_MAX;
        }
    }
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint64_t mask = m->merge_mask;
    const gemma_merge_entry_t *tbl = m->merges;
    for (uint64_t h = gemma_mix64(key) & mask;; h = (h + 1u) & mask) {
        uint64_t k = tbl[h].key;
        if (k == key) {
            if (out_id) *out_id = tbl[h].merged;
            return tbl[h].rank;
        }
        if (k == UINT64_MAX) return INT32_MAX;
    }
}

static inline int gemma_merge_before(gemma_queued_merge_t a, gemma_queued_merge_t b) {
    return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos);
}

static inline void gemma_heap_push(gemma_queued_merge_t *q, int64_t *qn, gemma_queued_merge_t x) {
    int64_t i = (*qn)++;
    while (i > 0) {
        int64_t parent = (i - 1) >> 1;
        if (!gemma_merge_before(x, q[parent])) break;
        q[i] = q[parent];
        i = parent;
    }
    q[i] = x;
}

static inline gemma_queued_merge_t gemma_heap_pop(gemma_queued_merge_t *q, int64_t *qn) {
    gemma_queued_merge_t top = q[0];
    gemma_queued_merge_t last = q[--(*qn)];
    int64_t n = *qn;
    int64_t i = 0;
    for (;;) {
        int64_t child = (i << 1) + 1;
        if (child >= n) break;
        if (child + 1 < n && gemma_merge_before(q[child + 1], q[child])) child++;
        if (!gemma_merge_before(q[child], last)) break;
        q[i] = q[child];
        i = child;
    }
    q[i] = last;
    return top;
}

static inline void gemma_try_push_merge(
    const gemma_model_t *m, gemma_queued_merge_t *q, int64_t *qn,
    int32_t pos, int32_t left, int32_t right
) {
    int32_t merged = 0;
    int32_t rk = gemma_find_merge(m, left, right, &merged);
    if (rk != INT32_MAX) gemma_heap_push(q, qn, (gemma_queued_merge_t){rk, pos, merged});
}

static int gemma_ensure_merge_scratch(gemma_merge_scratch_t *sc, int64_t n) {
    if (n > sc->symbols_cap) {
        int64_t cap = sc->symbols_cap ? sc->symbols_cap : 256;
        while (cap < n) cap *= 2;
        gemma_symbol_t *s = (gemma_symbol_t *)realloc(sc->symbols, (size_t)cap * sizeof(gemma_symbol_t));
        if (!s) return GEMMA_ERR_NOMEM;
        sc->symbols = s;
        sc->symbols_cap = cap;
    }
    int64_t q_need = 3 * n;
    if (q_need > sc->queue_cap) {
        int64_t cap = sc->queue_cap ? sc->queue_cap : 1024;
        while (cap < q_need) cap *= 2;
        gemma_queued_merge_t *q = (gemma_queued_merge_t *)realloc(sc->queue, (size_t)cap * sizeof(gemma_queued_merge_t));
        if (!q) return GEMMA_ERR_NOMEM;
        sc->queue = q;
        sc->queue_cap = cap;
    }
    return GEMMA_OK;
}

static int gemma_worker_ensure_seg_syms(gemma_worker_t *w, int64_t need) {
    if (need <= w->seg_syms_cap) return GEMMA_OK;
    int64_t cap = w->seg_syms_cap ? w->seg_syms_cap : 512;
    while (cap < need) cap *= 2;
    int32_t *buf = (int32_t *)realloc(w->seg_syms, (size_t)cap * sizeof(int32_t));
    if (!buf) return GEMMA_ERR_NOMEM;
    w->seg_syms = buf;
    w->seg_syms_cap = cap;
    return GEMMA_OK;
}

static int gemma_merge_linear_body(
    const gemma_model_t *m, gemma_row_sink_t *sink, int32_t *syms, int32_t *ranks, int32_t len,
    int32_t *cap_toks, int32_t cap_max, int32_t *cap_ntok
) {
    while (len > 1) {
        int32_t best_r = INT32_MAX, best_i = -1;
        for (int32_t i = 0; i + 1 < len; i++) {
            if (ranks[i] < best_r) {
                best_r = ranks[i];
                best_i = i;
            }
        }
        if (best_i < 0) break;
        int32_t out_id = 0;
        if (__builtin_expect(m->cmerges != NULL, 1)) {
            out_id = m->merge_out[best_r];
        } else {
            gemma_find_merge(m, syms[best_i], syms[best_i + 1], &out_id);
        }
        syms[best_i] = out_id;
        len--;
        for (int32_t k = best_i + 1; k < len; k++) syms[k] = syms[k + 1];
        for (int32_t k = best_i + 1; k + 1 < len; k++) ranks[k] = ranks[k + 1];
        if (best_i > 0) ranks[best_i - 1] = gemma_find_merge(m, syms[best_i - 1], syms[best_i], NULL);
        if (best_i + 1 < len) ranks[best_i] = gemma_find_merge(m, syms[best_i], syms[best_i + 1], NULL);
    }
    if (cap_ntok) {
        int32_t take = len < cap_max ? len : cap_max;
        for (int32_t i = 0; i < take; i++) cap_toks[i] = syms[i];
        *cap_ntok = len;
    }
    if (len <= 3) return gemma_sink_push_small(sink, syms, len);
    for (int32_t i = 0; i < len; i++) {
        if (gemma_sink_push1(sink, syms[i]) != 0) return -1;
    }
    return 0;
}

static int gemma_merge_heap_body(
    const gemma_model_t *m, gemma_symbol_t *s, gemma_queued_merge_t *q, int64_t n,
    gemma_row_sink_t *sink, int32_t *cap_toks, int32_t cap_max, int32_t *cap_ntok
) {
    int64_t qn = 0;
    for (int64_t i = 0; i + 1 < n; i++) {
        gemma_try_push_merge(m, q, &qn, (int32_t)i, s[i].id, s[i + 1].id);
    }
    while (qn > 0) {
        gemma_queued_merge_t top = gemma_heap_pop(q, &qn);
        gemma_symbol_t *cur = &s[top.pos];
        if (cur->len == 0 || cur->next == -1) continue;
        gemma_symbol_t *right = &s[cur->next];
        int32_t merged = 0;
        int32_t rk = gemma_find_merge(m, cur->id, right->id, &merged);
        if (rk == INT32_MAX || merged != top.merged) continue;
        cur->id   = top.merged;
        cur->len += right->len;
        cur->next = right->next;
        right->len = 0;
        if (cur->next != -1) s[cur->next].prev = top.pos;
        if (cur->prev != -1) gemma_try_push_merge(m, q, &qn, cur->prev, s[cur->prev].id, cur->id);
        if (cur->next != -1) gemma_try_push_merge(m, q, &qn, top.pos, cur->id, s[cur->next].id);
    }
    int32_t ntok = 0;
    for (int32_t idx = 0; idx != -1; idx = s[idx].next) {
        int32_t id = s[idx].id;
        if (cap_ntok) {
            if (ntok < cap_max) cap_toks[ntok] = id;
            if (ntok <= cap_max) ntok++;
        }
        if (gemma_sink_push1(sink, id) != 0) return -1;
    }
    if (cap_ntok) *cap_ntok = ntok;
    return 0;
}

static int gemma_merge_syms(
    const gemma_model_t *m,
    gemma_merge_scratch_t *sc,
    gemma_row_sink_t *sink,
    const int32_t *init_syms,
    int64_t n,
    int use_linear,
    int32_t *cap_toks,
    int32_t cap_max,
    int32_t *cap_ntok
) {
    if (n <= 0) {
        if (cap_ntok) *cap_ntok = 0;
        return 0;
    }
    if (n == 1) {
        if (cap_ntok) {
            if (cap_max >= 1) cap_toks[0] = init_syms[0];
            *cap_ntok = 1;
        }
        return gemma_sink_push1(sink, init_syms[0]);
    }
    if (use_linear && n <= GEMMA_LINEAR_MERGE_MAX) {
        int32_t syms[GEMMA_LINEAR_MERGE_MAX], ranks[GEMMA_LINEAR_MERGE_MAX];
        memcpy(syms, init_syms, (size_t)n * sizeof(int32_t));
        for (int32_t i = 0; i + 1 < (int32_t)n; i++) {
            ranks[i] = gemma_find_merge(m, syms[i], syms[i + 1], NULL);
        }
        return gemma_merge_linear_body(m, sink, syms, ranks, (int32_t)n, cap_toks, cap_max, cap_ntok);
    }

    gemma_symbol_t       sym_stack[GEMMA_STACK_MERGE_MAX];
    gemma_queued_merge_t q_stack[3 * GEMMA_STACK_MERGE_MAX];
    gemma_symbol_t       *s;
    gemma_queued_merge_t *q;
    if (n <= GEMMA_STACK_MERGE_MAX) {
        s = sym_stack;
        q = q_stack;
    } else {
        if (gemma_ensure_merge_scratch(sc, n) != GEMMA_OK) {
            sink->err = GEMMA_ERR_NOMEM;
            return -1;
        }
        s = sc->symbols;
        q = sc->queue;
    }
    for (int64_t i = 0; i < n; i++) {
        s[i].id   = init_syms[i];
        s[i].prev = (int32_t)(i - 1);
        s[i].next = (i + 1 < n) ? (int32_t)(i + 1) : -1;
        s[i].len  = 1;
    }
    return gemma_merge_heap_body(m, s, q, n, sink, cap_toks, cap_max, cap_ntok);
}

static int gemma_merge_ascii_core(
    const gemma_model_t *m,
    gemma_merge_scratch_t *sc,
    gemma_row_sink_t *sink,
    const uint8_t *p,
    int64_t n,
    int use_linear,
    int32_t *cap_toks,
    int32_t cap_max,
    int32_t *cap_ntok
) {
    if (use_linear && __builtin_expect(n <= GEMMA_LINEAR_MERGE_MAX, 1)) {
        int32_t syms[GEMMA_LINEAR_MERGE_MAX], ranks[GEMMA_LINEAR_MERGE_MAX];
        for (int64_t i = 0; i < n; i++) syms[i] = m->ascii_init_id[p[i]];
        for (int32_t i = 0; i + 1 < (int32_t)n; i++) {
            ranks[i] = gemma_find_merge(m, syms[i], syms[i + 1], NULL);
        }
        return gemma_merge_linear_body(m, sink, syms, ranks, (int32_t)n, cap_toks, cap_max, cap_ntok);
    }

    gemma_symbol_t       sym_stack[GEMMA_STACK_MERGE_MAX];
    gemma_queued_merge_t q_stack[3 * GEMMA_STACK_MERGE_MAX];
    gemma_symbol_t       *s;
    gemma_queued_merge_t *q;
    if (n <= GEMMA_STACK_MERGE_MAX) {
        s = sym_stack;
        q = q_stack;
    } else {
        if (gemma_ensure_merge_scratch(sc, n) != GEMMA_OK) {
            sink->err = GEMMA_ERR_NOMEM;
            return -1;
        }
        s = sc->symbols;
        q = sc->queue;
    }
    for (int64_t i = 0; i < n; i++) {
        s[i].id   = m->ascii_init_id[p[i]];
        s[i].prev = (int32_t)(i - 1);
        s[i].next = (i + 1 < n) ? (int32_t)(i + 1) : -1;
        s[i].len  = 1;
    }
    return gemma_merge_heap_body(m, s, q, n, sink, cap_toks, cap_max, cap_ntok);
}

GEMMA_CROSS_UNIT int gemma_is_self_ascii_token(
    const gemma_model_t *m, gemma_merge_scratch_t *sc, const uint8_t *p, int64_t n, int32_t want_id
) {
    for (int64_t i = 0; i < n; i++) {
        if (p[i] >= 0x80u) return 0;
    }
    int32_t out_buf[2];
    gemma_row_sink_t sink = {
        .ids = out_buf, .ids_cap = 2,
        .row_start = 0, .write_pos = 0, .uncut_len = 0,
        .cap = 2, .has_cap = 1, .err = GEMMA_OK,
    };
    int rc = gemma_merge_ascii_core(m, sc, &sink, p, n, 1, NULL, 0, NULL);
    if (rc != 0) return sink.err;
    return (sink.uncut_len == 1 && out_buf[0] == want_id) ? 1 : 0;
}

/* ---- Shared VocabSlot lookup for 9..16 B (register compare) and >16 B ---- */

static inline int32_t gemma_vocab_find_9_16(
    const gemma_model_t *m, uint64_t k0, uint64_t k1, uint64_t h2, const uint8_t *p, int64_t n
) {
    uint32_t h32 = (uint32_t)(h2 >> 32);
    uint64_t vmask = m->vocab_mask;
    const gemma_vocab_slot_t *vtbl = m->vocab;
#if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ != __ORDER_BIG_ENDIAN__)
    uint64_t m1 = GEMMA_LEN_MASK[n - 8];
    (void)p;
#endif
    for (uint64_t k = h2 & vmask;; k = (k + 1u) & vmask) {
        uint32_t meta = vtbl[k].meta;
        if (meta == 0) return -1;
        if ((meta & GEMMA_VOCAB_LEN_MASK) == (uint32_t)n && vtbl[k].u.ext.hash32 == h32) {
            const uint8_t *ap = m->vocab_arena + vtbl[k].u.ext.arena_off;
#if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ != __ORDER_BIG_ENDIAN__)
            uint64_t a0, a1;
            memcpy(&a0, ap, 8);
            memcpy(&a1, ap + 8, 8);
            if (a0 == k0 && (a1 & m1) == k1) return (int32_t)vtbl[k].id;
#else
            (void)k0; (void)k1;
            if (memcmp(ap, p, (size_t)n) == 0) return (int32_t)vtbl[k].id;
#endif
        }
    }
}

static inline int32_t gemma_vocab_find_long(const gemma_model_t *m, uint64_t h, const uint8_t *p, int64_t n) {
    uint32_t h32 = (uint32_t)(h >> 32);
    uint64_t vmask = m->vocab_mask;
    const gemma_vocab_slot_t *vtbl = m->vocab;
    for (uint64_t k = h & vmask;; k = (k + 1u) & vmask) {
        uint32_t meta = vtbl[k].meta;
        if (meta == 0) return -1;
        if ((meta & GEMMA_VOCAB_LEN_MASK) == (uint32_t)n &&
            vtbl[k].u.ext.hash32 == h32 &&
            memcmp(m->vocab_arena + vtbl[k].u.ext.arena_off, p, (size_t)n) == 0) {
            return (int32_t)vtbl[k].id;
        }
    }
}

/* Fast pure-ASCII piece emitter (HALO_GEMMA_PAIR_BARRIERS=1): L1(2..8B) / L2(9..16B) -> VocabSlot -> linear merge. */
static inline int gemma_emit_ascii_piece_fast(
    const gemma_model_t *m,
    gemma_worker_t *w,
    gemma_row_sink_t *sink,
    const uint8_t *p,
    int64_t n,
    const uint8_t *row_end,
    int use_l2
) {
    if (__builtin_expect(n <= GEMMA_L1_KEY_MAX, 1)) {
        uint64_t key = gemma_load_key8(p, n, row_end);
        uint64_t h   = gemma_hash_u64(key, (uint32_t)n);
        gemma_l1_slot_t *l1 = &w->cache[h & GEMMA_L1_CACHE_MASK];
        uint64_t payload = l1->payload;
        if (__builtin_expect(l1->packed_key == key && (payload & GEMMA_L1_LEN_MASK) == (uint64_t)n, 1)) {
            return gemma_l1_emit(sink, payload);
        }
        if (__builtin_expect(m->vocab != NULL, 1)) {
            uint64_t vmask = m->vocab_mask;
            const gemma_vocab_slot_t *vtbl = m->vocab;
            for (uint64_t k = h & vmask;; k = (k + 1u) & vmask) {
                uint32_t meta = vtbl[k].meta;
                if (meta == 0) break;
                if ((meta & GEMMA_VOCAB_LEN_MASK) == (uint32_t)n && vtbl[k].u.inline_bytes == key) {
                    int32_t id = (int32_t)vtbl[k].id;
                    if (gemma_l1_can_pack(1, &id)) {
                        l1->packed_key = key;
                        l1->payload    = gemma_l1_pack((uint32_t)n, 1, &id);
                    }
                    return gemma_sink_push1(sink, id);
                }
            }
        }
        int32_t cap_toks[3], cap_ntok = 0;
        if (gemma_merge_ascii_core(m, &w->scratch, sink, p, n, 1, cap_toks, 3, &cap_ntok) != 0) return -1;
        if (gemma_l1_can_pack(cap_ntok, cap_toks)) {
            l1->packed_key = key;
            l1->payload    = gemma_l1_pack((uint32_t)n, cap_ntok, cap_toks);
        }
        return 0;
    }

    if (__builtin_expect(n <= GEMMA_L2_KEY_MAX, 1)) {
        uint64_t k0 = gemma_load_key8(p, 8, row_end);
        uint64_t k1 = gemma_load_key8(p + 8, n - 8, row_end);
        uint64_t h2 = gemma_hash_u128(k0, k1, (uint32_t)n);
        gemma_l2_slot_t *s0 = use_l2 ? &w->cache16[h2 & GEMMA_L2_CACHE_MASK] : NULL;
        if (s0 && __builtin_expect(s0->len == (uint8_t)n && s0->key0 == k0 && s0->key1 == k1, 1)) {
            return gemma_sink_push_small(sink, s0->toks, s0->ntok);
        }
        if (__builtin_expect(m->vocab != NULL, 1)) {
            int32_t id = gemma_vocab_find_9_16(m, k0, k1, h2, p, n);
            if (id >= 0) {
                if (s0) {
                    s0->key0 = k0; s0->key1 = k1; s0->toks[0] = id;
                    s0->len = (uint8_t)n; s0->ntok = 1;
                }
                return gemma_sink_push1(sink, id);
            }
        }
        int32_t cap_toks[3], cap_ntok = 0;
        if (gemma_merge_ascii_core(m, &w->scratch, sink, p, n, 1, cap_toks, 3, &cap_ntok) != 0) return -1;
        if (s0 && cap_ntok >= 1 && cap_ntok <= 3) {
            s0->key0 = k0; s0->key1 = k1;
            s0->toks[0] = cap_toks[0];
            if (cap_ntok >= 2) s0->toks[1] = cap_toks[1];
            if (cap_ntok == 3) s0->toks[2] = cap_toks[2];
            s0->len = (uint8_t)n; s0->ntok = (uint8_t)cap_ntok;
        }
        return 0;
    }

    if (n <= GEMMA_VOCAB_MAX_KEY_LEN && m->vocab != NULL) {
        int32_t id = gemma_vocab_find_long(m, gemma_hash_bytes_long(p, n), p, n);
        if (id >= 0) return gemma_sink_push1(sink, id);
    }
    return gemma_merge_ascii_core(m, &w->scratch, sink, p, n, 1, NULL, 0, NULL);
}

/* Legacy pure-ASCII piece emitter (HALO_GEMMA_PAIR_BARRIERS=0): L1 -> VocabSlot -> 32B piece cache -> heap merge. */
static inline int gemma_emit_ascii_piece_legacy(
    const gemma_model_t *m,
    gemma_worker_t *w,
    gemma_row_sink_t *sink,
    const uint8_t *p,
    int64_t n,
    const uint8_t *row_end
) {
    if (__builtin_expect(n == 1, 0)) {
        return gemma_sink_push1(sink, m->ascii_init_id[p[0]]);
    }
    if (__builtin_expect(n <= GEMMA_L1_KEY_MAX, 1)) {
        uint64_t key = gemma_load_key8(p, n, row_end);
        uint64_t h   = gemma_hash_u64(key, (uint32_t)n);
        gemma_l1_slot_t *l1 = &w->cache[h & GEMMA_L1_CACHE_MASK];
        uint64_t payload = l1->payload;
        if (__builtin_expect(l1->packed_key == key && (payload & GEMMA_L1_LEN_MASK) == (uint64_t)n, 1)) {
            return gemma_l1_emit(sink, payload);
        }
        if (__builtin_expect(m->vocab != NULL, 1)) {
            uint64_t vmask = m->vocab_mask;
            const gemma_vocab_slot_t *vtbl = m->vocab;
            for (uint64_t k = h & vmask;; k = (k + 1u) & vmask) {
                uint32_t meta = vtbl[k].meta;
                if (meta == 0) break;
                if ((meta & GEMMA_VOCAB_LEN_MASK) == (uint32_t)n && vtbl[k].u.inline_bytes == key) {
                    int32_t id = (int32_t)vtbl[k].id;
                    if (gemma_l1_can_pack(1, &id)) {
                        l1->packed_key = key;
                        l1->payload    = gemma_l1_pack((uint32_t)n, 1, &id);
                    }
                    return gemma_sink_push1(sink, id);
                }
            }
        }
        gemma_piece_slot_t *slot = gemma_piece_slot(w, h);
        if (gemma_piece_hit(slot, h, p, n)) return gemma_sink_push_many(sink, slot->toks, slot->ntok);
        int32_t cap_toks[GEMMA_CAPTURE_TOK_MAX], cap_ntok = 0;
        if (gemma_merge_ascii_core(m, &w->scratch, sink, p, n, 0, cap_toks, GEMMA_CAPTURE_TOK_MAX, &cap_ntok) != 0) return -1;
        if (gemma_l1_can_pack(cap_ntok, cap_toks)) {
            l1->packed_key = key;
            l1->payload    = gemma_l1_pack((uint32_t)n, cap_ntok, cap_toks);
        } else {
            gemma_piece_store(slot, h, p, n, cap_toks, cap_ntok);
        }
        return 0;
    }

    uint64_t h;
    if (n <= GEMMA_L2_KEY_MAX) {
        uint64_t k0 = gemma_load_key8(p, 8, row_end);
        uint64_t k1 = gemma_load_key8(p + 8, n - 8, row_end);
        h = gemma_hash_u128(k0, k1, (uint32_t)n);
        if (m->vocab != NULL) {
            int32_t id = gemma_vocab_find_9_16(m, k0, k1, h, p, n);
            if (id >= 0) return gemma_sink_push1(sink, id);
        }
    } else {
        h = n <= GEMMA_VOCAB_MAX_KEY_LEN ? gemma_hash_bytes_long(p, n) : 0u;
        if (n <= GEMMA_VOCAB_MAX_KEY_LEN && m->vocab != NULL) {
            int32_t id = gemma_vocab_find_long(m, h, p, n);
            if (id >= 0) return gemma_sink_push1(sink, id);
        }
    }

    gemma_piece_slot_t *slot = n <= GEMMA_PIECE_KEY_MAX ? gemma_piece_slot(w, h) : NULL;
    if (gemma_piece_hit(slot, h, p, n)) return gemma_sink_push_many(sink, slot->toks, slot->ntok);
    int32_t cap_toks[GEMMA_CAPTURE_TOK_MAX], cap_ntok = 0;
    if (gemma_merge_ascii_core(m, &w->scratch, sink, p, n, 0, cap_toks, GEMMA_CAPTURE_TOK_MAX, &cap_ntok) != 0) return -1;
    gemma_piece_store(slot, h, p, n, cap_toks, cap_ntok);
    return 0;
}

#endif

#if GEMMA_UNIT_HOLDS(1) || GEMMA_UNIT_HOLDS(3)
/* ---- Strict RFC 3629 UTF-8 decoder ---- */

static inline int gemma_decode_utf8(
    const uint8_t *t, int64_t pos, int64_t n, int64_t *step_out, uint32_t *cp_out
) {
    uint8_t b0 = t[pos];
    if (__builtin_expect(b0 < 0x80u, 1)) {
        *step_out = 1;
        *cp_out = b0;
        return 0;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (__builtin_expect(pos + 2 > n, 0)) return -1;
        uint8_t b1 = t[pos + 1];
        if (__builtin_expect((b1 & 0xC0u) != 0x80u, 0)) return -1;
        *cp_out = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        *step_out = 2;
        return 0;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (__builtin_expect(pos + 3 > n, 0)) return -1;
        uint8_t b1 = t[pos + 1], b2 = t[pos + 2];
        if (__builtin_expect((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u, 0)) return -1;
        if (__builtin_expect((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u), 0)) return -1;
        *cp_out = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        *step_out = 3;
        return 0;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (__builtin_expect(pos + 4 > n, 0)) return -1;
        uint8_t b1 = t[pos + 1], b2 = t[pos + 2], b3 = t[pos + 3];
        if (__builtin_expect((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u, 0)) return -1;
        if (__builtin_expect((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u), 0)) return -1;
        *cp_out = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                  ((uint32_t)(b2 & 0x3Fu) << 6)  | (uint32_t)(b3 & 0x3Fu);
        *step_out = 4;
        return 0;
    }
    return -1;
}
#endif

#if GEMMA_UNIT_HOLDS(1)
/* ---- Added-token matching (flat sorted-edge UTF-8 trie, LeftmostLongest) ---- */

static inline int64_t gemma_match_added_inline(
    const gemma_model_t *m, const uint8_t *p, int64_t rem, int32_t *out_id
) {
    uint32_t node = 0;
    int64_t best_len = 0;
    int32_t best_id = -1;
    const gemma_trie_node_t *nodes = m->trie_nodes;
    const gemma_trie_edge_t *edges = m->trie_edges;

    for (int64_t k = 0; k < rem; k++) {
        uint8_t ch = p[k];
        const gemma_trie_node_t *nd = &nodes[node];
        uint32_t cnt = nd->edge_count;
        if (cnt == 0) break;
        const gemma_trie_edge_t *e = edges + nd->edge_start;
        uint32_t next = UINT32_MAX;
        if (cnt <= 8u) {
            for (uint32_t idx = 0; idx < cnt; idx++) {
                if (e[idx].ch == ch) { next = e[idx].next_node; break; }
                if (e[idx].ch > ch) break;
            }
        } else {
            uint32_t lo = 0, hi = cnt;
            while (lo < hi) {
                uint32_t mid = (lo + hi) >> 1;
                if (e[mid].ch < ch) lo = mid + 1u;
                else if (e[mid].ch > ch) hi = mid;
                else { next = e[mid].next_node; break; }
            }
        }
        if (next == UINT32_MAX) break;
        node = next;
        if (nodes[node].match_id >= 0) {
            best_id = nodes[node].match_id;
            best_len = k + 1;
        }
    }
    if (best_len > 0) *out_id = best_id;
    return best_len;
}

static int gemma_holds_fallback_added(const gemma_model_t *m, const uint8_t *t, int64_t n) {
    if (m->added_has_normalized) return 1;
    if (m->n_added == 0) return 0;
    const uint8_t *ab = m->added_bytes;
    for (int64_t i = 0; i < n; i++) {
        if (m->added_single_first >= 0) {
            const uint8_t *hit = (const uint8_t *)memchr(t + i, m->added_single_first, (size_t)(n - i));
            if (!hit) return 0;
            i = hit - t;
        } else if (!m->added_first[t[i]]) {
            continue;
        }
        for (int32_t a = 0; a < m->n_added; a++) {
            int32_t alen = m->added_entries[a].len;
            if (alen > 0 && alen <= n - i &&
                memcmp(t + i, ab + m->added_entries[a].offset, (size_t)alen) == 0) {
                return 1;
            }
        }
    }
    return 0;
}

/* ---- Branchless SSE2 fast-lower clique scanner + pair-barrier segment encoders ---- */

#if GEMMA_HAVE_X86_SSE2
static inline uint32_t gemma_non_fast_lower_mask16(const uint8_t *p) {
    /* Signed byte comparisons reject all non-ASCII bytes (>= 0x80 are negative) in one pass:
     * 'a'-1 (96) < b < 'z'+1 (123) and b != 'q'. */
    gemma_v16sc v;
    memcpy(&v, p, 16);
    const gemma_v16sc lo = {96,96,96,96,96,96,96,96,96,96,96,96,96,96,96,96};
    const gemma_v16sc hi = {123,123,123,123,123,123,123,123,123,123,123,123,123,123,123,123};
    const gemma_v16sc qv = {'q','q','q','q','q','q','q','q','q','q','q','q','q','q','q','q'};
    gemma_v16sc ok = (v > lo) & (hi > v) & (v != qv);
    return (~(uint32_t)__builtin_ia32_pmovmskb128((gemma_v16c)ok)) & 0xFFFFu;
}
#endif

static inline int64_t gemma_scan_fast_lower_run(
    const gemma_model_t *m, const uint8_t *seg, int64_t pos, int64_t seg_len, uint8_t *prev_io
) {
    int64_t j = pos + 1;
#if GEMMA_HAVE_X86_SSE2
    uint8_t prev = *prev_io;
    if (__builtin_expect(m->ascii_starts_fast_lower[prev], 1) && __builtin_expect(j + 16 <= seg_len, 1)) {
        uint32_t nf = gemma_non_fast_lower_mask16(seg + j);
        if (__builtin_expect(nf != 0u, 1)) {
            uint32_t k = (uint32_t)__builtin_ctz(nf);
            if (k > 0u) {
                j += k;
                *prev_io = seg[j - 1];
            }
        } else {
            j += 16;
            while (j + 16 <= seg_len) {
                nf = gemma_non_fast_lower_mask16(seg + j);
                if (nf != 0u) {
                    j += (uint32_t)__builtin_ctz(nf);
                    break;
                }
                j += 16;
            }
            *prev_io = seg[j - 1];
        }
    }
#else
    (void)m; (void)seg; (void)seg_len; (void)prev_io;
#endif
    return j;
}

static inline int gemma_flush_nonascii_piece(
    const gemma_model_t *m,
    gemma_worker_t *w,
    gemma_row_sink_t *sink,
    const uint8_t *piece_ptr,
    int64_t byte_len,
    const uint8_t *seg_end,
    const int32_t *syms,
    int64_t sym_len,
    int use_l2
) {
    if (sym_len == 1) return gemma_sink_push1(sink, syms[0]);
    /* Non-ASCII UTF-8 keys have bit 7 set in >= 1 byte, so they are 100% disjoint from ASCII keys in L1/L2. */
    if (byte_len >= 2 && byte_len <= GEMMA_L1_KEY_MAX) {
        uint64_t key = gemma_load_key8(piece_ptr, byte_len, seg_end);
        uint64_t h = gemma_hash_u64(key, (uint32_t)byte_len);
        gemma_l1_slot_t *slot = &w->cache[h & GEMMA_L1_CACHE_MASK];
        uint64_t payload = slot->payload;
        if (slot->packed_key == key && (payload & GEMMA_L1_LEN_MASK) == (uint64_t)byte_len) {
            return gemma_l1_emit(sink, payload);
        }
        int32_t cap_toks[3], cap_ntok = 0;
        if (gemma_merge_syms(m, &w->scratch, sink, syms, sym_len, 1, cap_toks, 3, &cap_ntok) != 0) return -1;
        if (gemma_l1_can_pack(cap_ntok, cap_toks)) {
            slot->packed_key = key;
            slot->payload    = gemma_l1_pack((uint32_t)byte_len, cap_ntok, cap_toks);
        }
        return 0;
    }
    if (use_l2 && byte_len > GEMMA_L1_KEY_MAX && byte_len <= GEMMA_L2_KEY_MAX) {
        uint64_t k0 = gemma_load_key8(piece_ptr, 8, seg_end);
        uint64_t k1 = gemma_load_key8(piece_ptr + 8, byte_len - 8, seg_end);
        uint64_t h2 = gemma_hash_u128(k0, k1, (uint32_t)byte_len);
        gemma_l2_slot_t *s0 = &w->cache16[h2 & GEMMA_L2_CACHE_MASK];
        if (s0->len == (uint8_t)byte_len && s0->key0 == k0 && s0->key1 == k1) {
            return gemma_sink_push_small(sink, s0->toks, s0->ntok);
        }
        int32_t cap_toks[3], cap_ntok = 0;
        if (gemma_merge_syms(m, &w->scratch, sink, syms, sym_len, 1, cap_toks, 3, &cap_ntok) != 0) return -1;
        if (cap_ntok >= 1 && cap_ntok <= 3) {
            s0->key0 = k0; s0->key1 = k1;
            s0->toks[0] = cap_toks[0];
            if (cap_ntok >= 2) s0->toks[1] = cap_toks[1];
            if (cap_ntok == 3) s0->toks[2] = cap_toks[2];
            s0->len = (uint8_t)byte_len; s0->ntok = (uint8_t)cap_ntok;
        }
        return 0;
    }
    return gemma_merge_syms(m, &w->scratch, sink, syms, sym_len, 1, NULL, 0, NULL);
}

static int gemma_encode_segment_ascii_pairs(
    const gemma_model_t *m,
    gemma_worker_t *w,
    gemma_row_sink_t *sink,
    const uint8_t *seg,
    int64_t seg_len,
    int use_l2,
    uint8_t *fb_reason
) {
    if (seg_len <= 0) return 0;
    const uint8_t *seg_end = seg + seg_len;
    const uint8_t *can_merge = m->ascii_can_merge;
    for (int64_t i = 0; i < seg_len;) {
        uint8_t prev = seg[i];
        int64_t j = gemma_scan_fast_lower_run(m, seg, i, seg_len, &prev);
        while (j < seg_len) {
            uint8_t c = seg[j];
            if (!can_merge[((uint32_t)prev << 7) | c]) break;
            prev = c;
            j++;
        }
        int64_t plen = j - i;
        if (plen == 1) {
            if (gemma_sink_push1(sink, m->ascii_init_id[prev]) != 0) return -1;
        } else {
            if (__builtin_expect(plen > GEMMA_MAX_SEG_SYMS, 0)) {
                *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                return 1;
            }
            if (gemma_emit_ascii_piece_fast(m, w, sink, seg + i, plen, seg_end, use_l2) != 0) return -1;
        }
        i = j;
    }
    return 0;
}

static int gemma_encode_segment_unicode_pairs(
    const gemma_model_t *m,
    gemma_worker_t *w,
    gemma_row_sink_t *sink,
    const uint8_t *seg,
    int64_t seg_len,
    int use_l2,
    uint8_t *fb_reason
) {
    if (seg_len <= 0) return 0;
    const uint8_t *seg_end = seg + seg_len;
    const uint8_t *can_merge = m->ascii_can_merge;
    int64_t sym_len = 0, piece_start = 0;
    int32_t prev_sym = -1;
    int prev_was_ascii = 0;
    uint8_t prev_ascii_byte = 0;

    for (int64_t pos = 0; pos < seg_len;) {
        if (sym_len == 0 && seg[pos] < 0x80u) {
            while (pos < seg_len && seg[pos] < 0x80u) {
                uint8_t prev = seg[pos];
                int64_t j = gemma_scan_fast_lower_run(m, seg, pos, seg_len, &prev);
                while (j < seg_len) {
                    uint8_t c = seg[j];
                    if (__builtin_expect(c >= 0x80u, 0)) break;
                    if (!can_merge[((uint32_t)prev << 7) | c]) break;
                    prev = c;
                    j++;
                }
                int64_t plen = j - pos;
                if (__builtin_expect(j == seg_len || seg[j] < 0x80u, 1)) {
                    if (plen == 1) {
                        if (gemma_sink_push1(sink, m->ascii_init_id[prev]) != 0) return -1;
                    } else {
                        if (__builtin_expect(plen > GEMMA_MAX_SEG_SYMS, 0)) {
                            *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                            return 1;
                        }
                        if (gemma_emit_ascii_piece_fast(m, w, sink, seg + pos, plen, seg_end, use_l2) != 0) return -1;
                    }
                    pos = j;
                    continue;
                }
                int64_t step = 0;
                uint32_t cp = 0;
                if (__builtin_expect(gemma_decode_utf8(seg, j, seg_len, &step, &cp) != 0, 0)) {
                    *fb_reason = GEMMA_FB_INVALID_UTF8;
                    return 1;
                }
                int32_t cur_syms[4];
                int32_t n_cur;
                int32_t cid = gemma_find_char_vocab(m, cp);
                if (cid >= 0) {
                    cur_syms[0] = cid;
                    n_cur = 1;
                } else {
                    for (int64_t b = 0; b < step; b++) cur_syms[b] = m->byte_fb_ids[seg[j + b]];
                    n_cur = (int32_t)step;
                }
                int can_cut = !(gemma_sym_flag(m, cur_syms[0]) & GEMMA_SYM_RA_FROM_ASCII) ||
                              (cur_syms[0] == m->sp_id &&
                               !(gemma_sym_flag(m, m->ascii_init_id[prev]) & GEMMA_SYM_RA_SP));
                if (can_cut) {
                    if (plen == 1) {
                        if (gemma_sink_push1(sink, m->ascii_init_id[prev]) != 0) return -1;
                    } else {
                        if (__builtin_expect(plen > GEMMA_MAX_SEG_SYMS, 0)) {
                            *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                            return 1;
                        }
                        if (gemma_emit_ascii_piece_fast(m, w, sink, seg + pos, plen, seg_end, use_l2) != 0) return -1;
                    }
                    if (gemma_worker_ensure_seg_syms(w, n_cur) != GEMMA_OK) {
                        sink->err = GEMMA_ERR_NOMEM;
                        return -1;
                    }
                    for (int32_t k = 0; k < n_cur; k++) w->seg_syms[k] = cur_syms[k];
                    sym_len = n_cur;
                    piece_start = j;
                } else {
                    if (__builtin_expect(plen + n_cur > GEMMA_MAX_SEG_SYMS, 0)) {
                        *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                        return 1;
                    }
                    if (gemma_worker_ensure_seg_syms(w, plen + n_cur) != GEMMA_OK) {
                        sink->err = GEMMA_ERR_NOMEM;
                        return -1;
                    }
                    for (int64_t k = 0; k < plen; k++) w->seg_syms[k] = m->ascii_init_id[seg[pos + k]];
                    for (int32_t k = 0; k < n_cur; k++) w->seg_syms[plen + k] = cur_syms[k];
                    sym_len = plen + n_cur;
                    piece_start = pos;
                }
                prev_sym = cur_syms[n_cur - 1];
                prev_was_ascii = 0;
                pos = j + step;
                break;
            }
            continue;
        }

        uint8_t b0 = seg[pos];
        if (b0 < 0x80u) {
            int32_t s0 = m->ascii_init_id[b0];
            uint8_t pf = gemma_sym_flag(m, prev_sym);
            int can_cut = !(pf & GEMMA_SYM_LA_TO_ASCII) ||
                          (s0 == m->sp_id && !(pf & GEMMA_SYM_RA_SP)) ||
                          (m->nl_id >= 0 && s0 == m->nl_id && !(pf & GEMMA_SYM_RA_NL)) ||
                          (prev_was_ascii && !can_merge[((uint32_t)prev_ascii_byte << 7) | b0]);
            if (can_cut) {
                if (__builtin_expect(sym_len > GEMMA_MAX_SEG_SYMS, 0)) {
                    *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                    return 1;
                }
                if (gemma_flush_nonascii_piece(
                        m, w, sink, seg + piece_start, pos - piece_start, seg_end, w->seg_syms, sym_len, use_l2
                    ) != 0) {
                    return -1;
                }
                sym_len = 0;
                continue;
            }
            if (gemma_worker_ensure_seg_syms(w, sym_len + 1) != GEMMA_OK) {
                sink->err = GEMMA_ERR_NOMEM;
                return -1;
            }
            w->seg_syms[sym_len++] = s0;
            prev_sym = s0;
            prev_was_ascii = 1;
            prev_ascii_byte = b0;
            pos += 1;
            continue;
        }

        int64_t step = 0;
        uint32_t cp = 0;
        if (__builtin_expect(gemma_decode_utf8(seg, pos, seg_len, &step, &cp) != 0, 0)) {
            *fb_reason = GEMMA_FB_INVALID_UTF8;
            return 1;
        }
        int32_t cur_syms[4];
        int32_t n_cur;
        int32_t cid = gemma_find_char_vocab(m, cp);
        if (cid >= 0) {
            cur_syms[0] = cid;
            n_cur = 1;
        } else {
            for (int64_t b = 0; b < step; b++) cur_syms[b] = m->byte_fb_ids[seg[pos + b]];
            n_cur = (int32_t)step;
        }
        if (sym_len > 0) {
            int32_t s0 = cur_syms[0];
            uint8_t pf = gemma_sym_flag(m, prev_sym);
            int can_cut = (s0 == m->sp_id && !(pf & GEMMA_SYM_RA_SP)) ||
                          (m->nl_id >= 0 && s0 == m->nl_id && !(pf & GEMMA_SYM_RA_NL)) ||
                          (prev_was_ascii && !(gemma_sym_flag(m, s0) & GEMMA_SYM_RA_FROM_ASCII));
            if (can_cut) {
                if (__builtin_expect(sym_len > GEMMA_MAX_SEG_SYMS, 0)) {
                    *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                    return 1;
                }
                if (gemma_flush_nonascii_piece(
                        m, w, sink, seg + piece_start, pos - piece_start, seg_end, w->seg_syms, sym_len, use_l2
                    ) != 0) {
                    return -1;
                }
                sym_len = 0;
            }
        }
        if (sym_len == 0) piece_start = pos;
        if (gemma_worker_ensure_seg_syms(w, sym_len + n_cur) != GEMMA_OK) {
            sink->err = GEMMA_ERR_NOMEM;
            return -1;
        }
        for (int32_t k = 0; k < n_cur; k++) w->seg_syms[sym_len++] = cur_syms[k];
        prev_sym = cur_syms[n_cur - 1];
        prev_was_ascii = 0;
        pos += step;
    }

    if (sym_len > 0) {
        if (__builtin_expect(sym_len > GEMMA_MAX_SEG_SYMS, 0)) {
            *fb_reason = GEMMA_FB_WORD_TOO_LONG;
            return 1;
        }
        if (gemma_flush_nonascii_piece(
                m, w, sink, seg + piece_start, seg_len - piece_start, seg_end, w->seg_syms, sym_len, use_l2
            ) != 0) {
            return -1;
        }
    }
    return 0;
}

/* ---- Legacy sp/nl segment encoders (used when HALO_GEMMA_PAIR_BARRIERS=0 or barrier_cuts=0) ---- */

static int gemma_encode_segment_ascii_spnl(
    const gemma_model_t *m,
    gemma_worker_t *w,
    gemma_row_sink_t *sink,
    const uint8_t *seg,
    int64_t seg_len,
    uint8_t *fb_reason
) {
    if (seg_len <= 0) return 0;
    const uint8_t *seg_end = seg + seg_len;
    if (!m->use_barrier_cuts) {
        if (__builtin_expect(seg_len > GEMMA_MAX_SEG_SYMS, 0)) {
            *fb_reason = GEMMA_FB_WORD_TOO_LONG;
            return 1;
        }
        return gemma_emit_ascii_piece_legacy(m, w, sink, seg, seg_len, seg_end);
    }
    const uint8_t *can_sp = m->ascii_can_precede_sp;
    const uint8_t *can_nl = m->ascii_can_precede_nl;
    for (int64_t i = 0; i < seg_len;) {
        int64_t j = i + 1;
        while (j < seg_len) {
            uint8_t c = seg[j];
            if (c == ' ' && !can_sp[seg[j - 1]]) break;
            if (c == '\n' && !can_nl[seg[j - 1]]) break;
            j++;
        }
        if (__builtin_expect(j - i > GEMMA_MAX_SEG_SYMS, 0)) {
            *fb_reason = GEMMA_FB_WORD_TOO_LONG;
            return 1;
        }
        if (gemma_emit_ascii_piece_legacy(m, w, sink, seg + i, j - i, seg_end) != 0) return -1;
        i = j;
    }
    return 0;
}

static int gemma_encode_segment_unicode_spnl(
    const gemma_model_t *m,
    gemma_worker_t *w,
    gemma_row_sink_t *sink,
    const uint8_t *seg,
    int64_t seg_len,
    uint8_t *fb_reason
) {
    if (seg_len <= 0) return 0;
    const uint8_t *seg_end = seg + seg_len;
    int64_t piece_start = 0, sym_len = 0;
    int piece_has_any = 0, piece_is_ascii = 1;
    int32_t prev_sym = -1;

    for (int64_t pos = 0; pos < seg_len;) {
        int64_t step = 0;
        uint32_t cp = 0;
        if (__builtin_expect(gemma_decode_utf8(seg, pos, seg_len, &step, &cp) != 0, 0)) {
            *fb_reason = GEMMA_FB_INVALID_UTF8;
            return 1;
        }
        int32_t cur_syms[4];
        int32_t n_cur;
        if (step == 1) {
            cur_syms[0] = m->ascii_init_id[cp];
            n_cur = 1;
        } else {
            int32_t cid = gemma_find_char_vocab(m, cp);
            if (cid >= 0) {
                cur_syms[0] = cid;
                n_cur = 1;
            } else {
                for (int64_t b = 0; b < step; b++) cur_syms[b] = m->byte_fb_ids[seg[pos + b]];
                n_cur = (int32_t)step;
            }
        }
        if (piece_has_any && m->use_barrier_cuts) {
            int32_t s0 = cur_syms[0];
            uint8_t pf = gemma_sym_flag(m, prev_sym);
            int can_cut = (s0 == m->sp_id && !(pf & GEMMA_SYM_RA_SP)) ||
                          (m->nl_id >= 0 && s0 == m->nl_id && !(pf & GEMMA_SYM_RA_NL));
            if (can_cut) {
                if (piece_is_ascii) {
                    int64_t plen = pos - piece_start;
                    if (__builtin_expect(plen > GEMMA_MAX_SEG_SYMS, 0)) {
                        *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                        return 1;
                    }
                    if (gemma_emit_ascii_piece_legacy(m, w, sink, seg + piece_start, plen, seg_end) != 0) return -1;
                } else {
                    if (__builtin_expect(sym_len > GEMMA_MAX_SEG_SYMS, 0)) {
                        *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                        return 1;
                    }
                    if (gemma_merge_syms(m, &w->scratch, sink, w->seg_syms, sym_len, 0, NULL, 0, NULL) != 0) return -1;
                }
                piece_start = pos;
                piece_has_any = 0;
                piece_is_ascii = 1;
                sym_len = 0;
            }
        }
        if (piece_is_ascii && step == 1) {
            piece_has_any = 1;
            prev_sym = cur_syms[0];
            pos += 1;
            continue;
        }
        if (piece_is_ascii) {
            int64_t ascii_prefix = pos - piece_start;
            if (gemma_worker_ensure_seg_syms(w, ascii_prefix + n_cur) != GEMMA_OK) {
                sink->err = GEMMA_ERR_NOMEM;
                return -1;
            }
            for (int64_t k = 0; k < ascii_prefix; k++) w->seg_syms[k] = m->ascii_init_id[seg[piece_start + k]];
            sym_len = ascii_prefix;
            piece_is_ascii = 0;
        } else if (gemma_worker_ensure_seg_syms(w, sym_len + n_cur) != GEMMA_OK) {
            sink->err = GEMMA_ERR_NOMEM;
            return -1;
        }
        for (int32_t j = 0; j < n_cur; j++) w->seg_syms[sym_len++] = cur_syms[j];
        piece_has_any = 1;
        prev_sym = cur_syms[n_cur - 1];
        pos += step;
    }

    if (piece_has_any) {
        if (piece_is_ascii) {
            int64_t plen = seg_len - piece_start;
            if (__builtin_expect(plen > GEMMA_MAX_SEG_SYMS, 0)) {
                *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                return 1;
            }
            if (gemma_emit_ascii_piece_legacy(m, w, sink, seg + piece_start, plen, seg_end) != 0) return -1;
        } else {
            if (__builtin_expect(sym_len > GEMMA_MAX_SEG_SYMS, 0)) {
                *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                return 1;
            }
            if (gemma_merge_syms(m, &w->scratch, sink, w->seg_syms, sym_len, 0, NULL, 0, NULL) != 0) return -1;
        }
    }
    return 0;
}

static inline int gemma_encode_segment(
    const gemma_model_t *m,
    gemma_worker_t *w,
    gemma_row_sink_t *sink,
    const uint8_t *seg,
    int64_t seg_len,
    int is_ascii,
    const gemma_encode_opts_t *opts,
    uint8_t *fb_reason
) {
    if (__builtin_expect(m->use_barrier_cuts && opts->use_pair_barriers, 1)) {
        int use_l2 = opts->use_piece_cache != 0;
        return is_ascii ? gemma_encode_segment_ascii_pairs(m, w, sink, seg, seg_len, use_l2, fb_reason)
                        : gemma_encode_segment_unicode_pairs(m, w, sink, seg, seg_len, use_l2, fb_reason);
    }
    return is_ascii ? gemma_encode_segment_ascii_spnl(m, w, sink, seg, seg_len, fb_reason)
                    : gemma_encode_segment_unicode_spnl(m, w, sink, seg, seg_len, fb_reason);
}

/* ---- Row encoder with LeftmostLongest added-token splitting ---- */

static int gemma_encode_row(
    const gemma_model_t       *m,
    gemma_worker_t            *w,
    gemma_row_sink_t          *sink,
    const uint8_t             *ptr,
    int64_t                    len,
    const gemma_encode_opts_t *opts,
    uint8_t                   *fb_reason
) {
    uint32_t scan_flags = gemma_scan_dispatch(m, ptr, len);
    int is_ascii = (scan_flags & GEMMA_SCAN_NON_ASCII) == 0;
    int check_added = (m->added_mode == GEMMA_ADDED_MODE_INLINE) &&
                      ((scan_flags & GEMMA_SCAN_HAS_TRIGGER) != 0);

    if (!check_added) {
        return gemma_encode_segment(m, w, sink, ptr, len, is_ascii, opts, fb_reason);
    }

    int64_t seg_start = 0;
    for (int64_t p = 0; p < len;) {
        if (m->added_first[ptr[p]]) {
            int32_t added_id = 0;
            int64_t mlen = gemma_match_added_inline(m, ptr + p, len - p, &added_id);
            if (mlen > 0) {
                if (__builtin_expect(opts->encode_special_tokens != 0, 0)) {
                    *fb_reason = GEMMA_FB_ADDED_TOKEN;
                    return 1;
                }
                if (p > seg_start) {
                    int rc = gemma_encode_segment(
                        m, w, sink, ptr + seg_start, p - seg_start, is_ascii, opts, fb_reason
                    );
                    if (rc != 0) return rc;
                }
                if (gemma_sink_push1(sink, added_id) != 0) return -1;
                p += mlen;
                seg_start = p;
                continue;
            }
        }
        p++;
    }
    if (seg_start < len) {
        return gemma_encode_segment(m, w, sink, ptr + seg_start, len - seg_start, is_ascii, opts, fb_reason);
    }
    return 0;
}

/* ---- Single-thread range encoder ---- */

int32_t gemma_encode_range(
    const gemma_model_t       *m,
    gemma_worker_t            *w,
    const gemma_str_t         *rows,
    const gemma_encode_opts_t *opts,
    gemma_chunk_out_t         *out
) {
    if (!m || !w || !opts || !out || out->row_begin < 0 || out->row_end < out->row_begin ||
        out->ids_cap < 0 || out->fallback_cap < 0 || opts->n_eos < 0 ||
        (opts->n_eos > 0 && !opts->eos)) {
        if (out) out->status = GEMMA_ERR_ARGS;
        return GEMMA_ERR_ARGS;
    }

    int64_t n_rows = out->row_end - out->row_begin;
    if (n_rows > 0 && (!rows || !out->offsets)) {
        out->status = GEMMA_ERR_ARGS;
        return GEMMA_ERR_ARGS;
    }
    if (out->ids_cap > 0 && !out->ids) {
        out->status = GEMMA_ERR_ARGS;
        return GEMMA_ERR_ARGS;
    }
    if (out->fallback_cap > 0 && !out->fallback_rows) {
        out->status = GEMMA_ERR_ARGS;
        return GEMMA_ERR_ARGS;
    }

    if (!opts->use_pair_barriers && opts->use_piece_cache && !w->pieces) {
        w->pieces = (gemma_piece_slot_t *)calloc(GEMMA_PIECE_CACHE_SLOTS, sizeof(gemma_piece_slot_t));
    }

    out->ids_len          = 0;
    out->n_fallback       = 0;
    out->n_empty          = 0;
    out->rows_done        = 0;
    out->longest_uncut    = 0;
    out->has_invalid_utf8 = 0;
    out->status           = GEMMA_OK;

    if (out->offsets) out->offsets[0] = 0;
    if (n_rows == 0) return GEMMA_OK;

    int64_t safe_ids_cap = out->ids_cap < (int64_t)INT32_MAX ? out->ids_cap : (int64_t)INT32_MAX;

    for (int64_t k = 0; k < n_rows; k++) {
        int64_t r = out->row_begin + k;
        const uint8_t *ptr = rows[r].ptr;
        int64_t len = rows[r].len;

        if (len <= 0 || !ptr) {
            out->n_empty++;
            out->offsets[k + 1] = (int32_t)out->ids_len;
            out->rows_done = k + 1;
            continue;
        }

        if (__builtin_expect(m->added_mode == GEMMA_ADDED_MODE_FALLBACK, 0)) {
            if (gemma_holds_fallback_added(m, ptr, len)) {
                if (out->n_fallback < out->fallback_cap) {
                    out->fallback_rows[out->n_fallback] = r;
                    if (out->fallback_reasons) out->fallback_reasons[out->n_fallback] = GEMMA_FB_ADDED_TOKEN;
                } else {
                    out->status = GEMMA_ERR_FALLBACK_CAP;
                    return out->status;
                }
                out->n_fallback++;
                out->offsets[k + 1] = (int32_t)out->ids_len;
                out->rows_done = k + 1;
                continue;
            }
        }

        gemma_row_sink_t sink = {
            .ids       = out->ids,
            .ids_cap   = safe_ids_cap,
            .row_start = out->ids_len,
            .write_pos = out->ids_len,
            .uncut_len = 0,
            .cap       = opts->cap,
            .has_cap   = opts->has_cap,
            .err       = GEMMA_OK,
        };

        uint8_t fb_reason = GEMMA_FB_NONE;
        int rc = gemma_encode_row(m, w, &sink, ptr, len, opts, &fb_reason);
        if (__builtin_expect(rc < 0, 0)) {
            out->status = sink.err ? sink.err : GEMMA_ERR_NOMEM;
            return out->status;
        }
        if (__builtin_expect(rc > 0, 0)) {
            if (fb_reason == GEMMA_FB_INVALID_UTF8) out->has_invalid_utf8 = 1;
            if (out->n_fallback < out->fallback_cap) {
                out->fallback_rows[out->n_fallback] = r;
                if (out->fallback_reasons) out->fallback_reasons[out->n_fallback] = fb_reason;
            } else {
                out->status = GEMMA_ERR_FALLBACK_CAP;
                return out->status;
            }
            out->n_fallback++;
            out->offsets[k + 1] = (int32_t)out->ids_len;
            out->rows_done = k + 1;
            continue;
        }

        if (sink.uncut_len > out->longest_uncut) out->longest_uncut = sink.uncut_len;

        int64_t kept;
        if (!opts->has_cap) {
            kept = sink.uncut_len;
        } else if (opts->cap >= 0) {
            kept = sink.uncut_len < opts->cap ? sink.uncut_len : opts->cap;
        } else {
            kept = sink.uncut_len + opts->cap;
            if (kept < 0) kept = 0;
        }

        int64_t final_pos = sink.row_start + kept;
        if (opts->n_eos > 0) {
            if (__builtin_expect(final_pos + opts->n_eos > safe_ids_cap, 0)) {
                out->status = GEMMA_ERR_OVERFLOW;
                return out->status;
            }
            memcpy(out->ids + final_pos, opts->eos, (size_t)opts->n_eos * sizeof(int32_t));
            final_pos += opts->n_eos;
        }

        if (final_pos == sink.row_start) out->n_empty++;
        out->ids_len = final_pos;
        out->offsets[k + 1] = (int32_t)final_pos;
        out->rows_done = k + 1;
    }

    return GEMMA_OK;
}

#endif

#if GEMMA_UNIT_HOLDS(2)
/* ---- Multi-thread chunk dispatcher & worker lifecycle ---- */

typedef struct {
    const gemma_model_t       *m;
    const gemma_str_t         *rows;
    const gemma_encode_opts_t *opts;
    gemma_chunk_out_t         *chunks;
    int32_t                    n_chunks;
    atomic_int                 next_chunk;
    atomic_int                 alloc_err;
} gemma_batch_ctx_t;

typedef struct {
    gemma_batch_ctx_t *ctx;
    gemma_worker_t    *worker; /* NULL: allocate thread-locally so caches fault in parallel */
} gemma_thread_arg_t;

static void *gemma_chunk_worker_main(void *arg) {
    gemma_thread_arg_t *ta = (gemma_thread_arg_t *)arg;
    gemma_batch_ctx_t *ctx = ta->ctx;
    gemma_worker_t *w = ta->worker;
    int own = (w == NULL);
    if (own) {
        w = gemma_worker_create();
        if (!w) {
            atomic_store_explicit(&ctx->alloc_err, GEMMA_ERR_NOMEM, memory_order_relaxed);
            return NULL;
        }
    }
    for (;;) {
        int32_t idx = atomic_fetch_add_explicit(&ctx->next_chunk, 1, memory_order_relaxed);
        if (idx >= ctx->n_chunks) break;
        gemma_encode_range(ctx->m, w, ctx->rows, ctx->opts, &ctx->chunks[idx]);
    }
    if (own) gemma_worker_free(w);
    return NULL;
}

int32_t gemma_encode_chunks(
    const gemma_model_t       *m,
    gemma_worker_t *const     *workers,
    int32_t                    n_threads,
    const gemma_str_t         *rows,
    const gemma_encode_opts_t *opts,
    gemma_chunk_out_t         *chunks,
    int32_t                    n_chunks
) {
    if (!m || !opts || n_threads < 1 || n_chunks < 0 || (n_chunks > 0 && !chunks)) {
        return GEMMA_ERR_ARGS;
    }
    if (n_chunks == 0) return GEMMA_OK;

    int32_t active = n_threads < n_chunks ? n_threads : n_chunks;
    if (workers) {
        for (int32_t t = 0; t < active; t++) {
            if (!workers[t]) return GEMMA_ERR_ARGS;
        }
    }

    if (active == 1) {
        gemma_worker_t *w = workers ? workers[0] : gemma_worker_create();
        if (!w) return GEMMA_ERR_NOMEM;
        int32_t first_err = GEMMA_OK;
        for (int32_t c = 0; c < n_chunks; c++) {
            int32_t rc = gemma_encode_range(m, w, rows, opts, &chunks[c]);
            if (rc != GEMMA_OK && first_err == GEMMA_OK) first_err = rc;
        }
        if (!workers) gemma_worker_free(w);
        return first_err;
    }

    gemma_batch_ctx_t ctx = {
        .m = m, .rows = rows, .opts = opts, .chunks = chunks, .n_chunks = n_chunks,
    };
    atomic_init(&ctx.next_chunk, 0);
    atomic_init(&ctx.alloc_err, GEMMA_OK);

    pthread_t *threads = (pthread_t *)calloc((size_t)active, sizeof(pthread_t));
    uint8_t   *started = (uint8_t *)calloc((size_t)active, 1);
    gemma_thread_arg_t *targs = (gemma_thread_arg_t *)calloc((size_t)active, sizeof(gemma_thread_arg_t));
    if (!threads || !started || !targs) {
        free(threads); free(started); free(targs);
        return GEMMA_ERR_NOMEM;
    }

    for (int32_t t = 0; t < active; t++) {
        targs[t].ctx    = &ctx;
        targs[t].worker = workers ? workers[t] : NULL;
    }
    for (int32_t t = 1; t < active; t++) {
        started[t] = (pthread_create(&threads[t], NULL, gemma_chunk_worker_main, &targs[t]) == 0) ? 1 : 0;
    }
    gemma_chunk_worker_main(&targs[0]);
    for (int32_t t = 1; t < active; t++) {
        if (started[t]) pthread_join(threads[t], NULL);
    }

    free(threads); free(started); free(targs);

    int32_t alloc_err = atomic_load_explicit(&ctx.alloc_err, memory_order_relaxed);
    if (alloc_err != GEMMA_OK) return alloc_err;

    int32_t first_err = GEMMA_OK;
    for (int32_t c = 0; c < n_chunks; c++) {
        if (chunks[c].status != GEMMA_OK && first_err == GEMMA_OK) first_err = chunks[c].status;
    }
    return first_err;
}

gemma_worker_t *gemma_worker_create(void) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, sizeof(gemma_worker_t)) != 0 || !ptr) return NULL;
    memset(ptr, 0, sizeof(gemma_worker_t));
    return (gemma_worker_t *)ptr;
}

void gemma_worker_reset_cache(gemma_worker_t *w) {
    if (!w) return;
    memset(w->cache, 0, sizeof(w->cache));
    memset(w->cache16, 0, sizeof(w->cache16));
    if (w->pieces) memset(w->pieces, 0, (size_t)GEMMA_PIECE_CACHE_SLOTS * sizeof(gemma_piece_slot_t));
}

void gemma_worker_free(gemma_worker_t *w) {
    if (!w) return;
    free(w->pieces);
    free(w->scratch.symbols);
    free(w->scratch.queue);
    free(w->seg_syms);
    free(w);
}

#endif

#if GEMMA_UNIT_HOLDS(3)
/* ---- Exact 128x128 Pair-Barrier & Symbol-Flag Fixpoint over Live MergeMap ---- */

GEMMA_CROSS_UNIT uint64_t gemma_pow2_for_load75(uint64_t n) {
    uint64_t need = n + (n / 3u) + 16u;
    uint64_t cap = 16u;
    while (cap < need) {
        if (cap > (UINT64_MAX >> 1)) return 0;
        cap <<= 1;
    }
    return cap;
}

static int gemma_compute_barrier_tables(
    gemma_model_t *m,
    int64_t v_count,
    const int32_t *ml_in,
    const int32_t *mr_in,
    const int32_t *mo_in,
    int64_t n_merges_in,
    int has_dup
) {
    uint8_t *sf = (uint8_t *)calloc(v_count > 0 ? (size_t)v_count : 1u, 1);
    if (!sf) return -1;

    memset(m->ascii_can_merge, 0, sizeof(m->ascii_can_merge));
    memset(m->ascii_starts_fast_lower, 0, sizeof(m->ascii_starts_fast_lower));

    if (n_merges_in == 0) {
        m->sym_flags   = sf;
        m->ra_bits     = v_count;
        m->ra_sp_count = 0;
        m->ra_nl_count = 0;
        memset(m->ascii_can_precede_sp, 0, 128);
        memset(m->ascii_can_precede_nl, m->nl_id >= 0 ? 0 : 1, 128);
        return 0;
    }

    int32_t *dup_l = NULL, *dup_r = NULL, *dup_w = NULL;
    const int32_t *ml = ml_in, *mr = mr_in, *mo = mo_in;
    int64_t n_live = n_merges_in;

    if (has_dup) {
        uint64_t mcap = m->merge_mask + 1u;
        n_live = 0;
        if (m->cmerges) {
            for (uint64_t h = 0; h < mcap; h++) if (m->cmerges[h] != UINT64_MAX) n_live++;
        } else {
            for (uint64_t h = 0; h < mcap; h++) if (m->merges[h].key != UINT64_MAX) n_live++;
        }
        dup_l = (int32_t *)malloc((size_t)(n_live > 0 ? n_live : 1) * sizeof(int32_t));
        dup_r = (int32_t *)malloc((size_t)(n_live > 0 ? n_live : 1) * sizeof(int32_t));
        dup_w = (int32_t *)malloc((size_t)(n_live > 0 ? n_live : 1) * sizeof(int32_t));
        if (!dup_l || !dup_r || !dup_w) {
            free(sf); free(dup_l); free(dup_r); free(dup_w);
            return -1;
        }
        int64_t idx = 0;
        if (m->cmerges) {
            for (uint64_t h = 0; h < mcap; h++) {
                uint64_t v = m->cmerges[h];
                if (v == UINT64_MAX) continue;
                dup_l[idx] = (int32_t)(v >> 44);
                dup_r[idx] = (int32_t)((v >> 24) & 0xFFFFFu);
                dup_w[idx] = m->merge_out[v & 0xFFFFFFu];
                idx++;
            }
        } else {
            for (uint64_t h = 0; h < mcap; h++) {
                uint64_t k = m->merges[h].key;
                if (k == UINT64_MAX) continue;
                dup_l[idx] = (int32_t)(k >> 32);
                dup_r[idx] = (int32_t)k;
                dup_w[idx] = m->merges[h].merged;
                idx++;
            }
        }
        ml = dup_l; mr = dup_r; mo = dup_w;
    }

    uint64_t *llo = (uint64_t *)calloc((size_t)v_count, sizeof(uint64_t));
    uint64_t *lhi = (uint64_t *)calloc((size_t)v_count, sizeof(uint64_t));
    uint64_t *rlo = (uint64_t *)calloc((size_t)v_count, sizeof(uint64_t));
    uint64_t *rhi = (uint64_t *)calloc((size_t)v_count, sizeof(uint64_t));
    if (!llo || !lhi || !rlo || !rhi) {
        free(sf); free(dup_l); free(dup_r); free(dup_w);
        free(llo); free(lhi); free(rlo); free(rhi);
        return -1;
    }

    for (int c = 0; c < 128; c++) {
        int32_t s = m->ascii_init_id[c];
        if (c < 64) {
            llo[s] |= 1ULL << c;
            rlo[s] |= 1ULL << c;
        } else {
            lhi[s] |= 1ULL << (c - 64);
            rhi[s] |= 1ULL << (c - 64);
        }
    }

    /* Forward fixpoint: FirstAscii(w) |= FirstAscii(l), LastAscii(w) |= LastAscii(r). */
    for (;;) {
        int changed = 0;
        for (int64_t i = 0; i < n_live; i++) {
            uint32_t l = (uint32_t)ml[i], r = (uint32_t)mr[i], w = (uint32_t)mo[i];
            if ((llo[w] | llo[l]) != llo[w] || (lhi[w] | lhi[l]) != lhi[w]) {
                llo[w] |= llo[l];
                lhi[w] |= lhi[l];
                changed = 1;
            }
            if ((rlo[w] | rlo[r]) != rlo[w] || (rhi[w] | rhi[r]) != rhi[w]) {
                rlo[w] |= rlo[r];
                rhi[w] |= rhi[r];
                changed = 1;
            }
        }
        if (!changed) break;
    }

    /* Direct crossing pairs & initial per-symbol boundary seeds. */
    uint64_t can_lo[128] = {0}, can_hi[128] = {0};
    uint64_t sp_bit = 1ULL << (uint32_t)' ';
    uint64_t nl_bit = (m->nl_id >= 0) ? (1ULL << (uint32_t)'\n') : 0ULL;
    for (int64_t i = 0; i < n_live; i++) {
        uint32_t l = (uint32_t)ml[i], r = (uint32_t)mr[i];
        uint64_t rl = rlo[l], rh = rhi[l], ll = llo[r], lh = lhi[r];
        if (ll | lh) sf[l] |= GEMMA_SYM_LA_TO_ASCII;
        if (rl | rh) sf[r] |= GEMMA_SYM_RA_FROM_ASCII;
        if (ll & sp_bit) sf[l] |= GEMMA_SYM_RA_SP;
        if (nl_bit && (ll & nl_bit)) sf[l] |= GEMMA_SYM_RA_NL;
        while (rl) {
            int a = __builtin_ctzll(rl);
            rl &= rl - 1u;
            can_lo[a] |= ll;
            can_hi[a] |= lh;
        }
        while (rh) {
            int a = 64 + __builtin_ctzll(rh);
            rh &= rh - 1u;
            can_lo[a] |= ll;
            can_hi[a] |= lh;
        }
    }

    /* Backward fixpoint: right-leaf closure for RA_SP/RA_NL/LA_TO_ASCII, left-leaf closure for RA_FROM_ASCII. */
    for (;;) {
        int changed = 0;
        for (int64_t i = n_live - 1; i >= 0; i--) {
            uint32_t l = (uint32_t)ml[i], r = (uint32_t)mr[i], w = (uint32_t)mo[i];
            uint8_t fw = sf[w];
            if (!fw) continue;
            uint8_t rp = fw & (GEMMA_SYM_RA_SP | GEMMA_SYM_RA_NL | GEMMA_SYM_LA_TO_ASCII);
            if ((sf[r] | rp) != sf[r]) {
                sf[r] |= rp;
                changed = 1;
            }
            uint8_t lp = fw & GEMMA_SYM_RA_FROM_ASCII;
            if ((sf[l] | lp) != sf[l]) {
                sf[l] |= lp;
                changed = 1;
            }
        }
        if (!changed) break;
    }

    for (int a = 0; a < 128; a++) {
        for (int b = 0; b < 128; b++) {
            m->ascii_can_merge[(a << 7) | b] =
                (uint8_t)((b < 64) ? ((can_lo[a] >> b) & 1u) : ((can_hi[a] >> (b - 64)) & 1u));
        }
    }

    /* Verify whether {'a'..'z'} \ {'q'} forms an exact merge clique; if so, mark all bytes that can precede it. */
    int clique_ok = 1;
    for (int a = 'a'; a <= 'z' && clique_ok; a++) {
        if (a == 'q') continue;
        for (int b = 'a'; b <= 'z'; b++) {
            if (b == 'q') continue;
            if (!m->ascii_can_merge[(a << 7) | b]) {
                clique_ok = 0;
                break;
            }
        }
    }
    if (clique_ok) {
        for (int a = 0; a < 128; a++) {
            int ok = 1;
            for (int b = 'a'; b <= 'z'; b++) {
                if (b == 'q') continue;
                if (!m->ascii_can_merge[(a << 7) | b]) {
                    ok = 0;
                    break;
                }
            }
            m->ascii_starts_fast_lower[a] = (uint8_t)ok;
        }
    }

    int64_t sp_cnt = 0, nl_cnt = 0;
    for (int64_t id = 0; id < v_count; id++) {
        if (sf[id] & GEMMA_SYM_RA_SP) sp_cnt++;
        if (sf[id] & GEMMA_SYM_RA_NL) nl_cnt++;
    }
    for (int c = 0; c < 128; c++) {
        uint8_t f = sf[m->ascii_init_id[c]];
        m->ascii_can_precede_sp[c] = (uint8_t)((f & GEMMA_SYM_RA_SP) != 0);
        m->ascii_can_precede_nl[c] = (m->nl_id >= 0) ? (uint8_t)((f & GEMMA_SYM_RA_NL) != 0) : 1u;
    }

    free(dup_l); free(dup_r); free(dup_w);
    free(llo); free(lhi); free(rlo); free(rhi);

    m->sym_flags   = sf;
    m->ra_bits     = v_count;
    m->ra_sp_count = sp_cnt;
    m->ra_nl_count = nl_cnt;
    return 0;
}

/* ---- Flat sorted-edge UTF-8 trie builder ---- */

typedef struct {
    int32_t  match_id;
    uint8_t  match_flags;
    uint32_t first_edge;
    uint16_t edge_count;
} gemma_tbuild_node_t;

typedef struct {
    uint8_t  ch;
    uint32_t next_node;
    uint32_t sibling;
} gemma_tbuild_edge_t;

static int gemma_is_valid_utf8_buf(const uint8_t *p, int64_t n) {
    for (int64_t pos = 0; pos < n;) {
        int64_t step = 0;
        uint32_t cp = 0;
        if (gemma_decode_utf8(p, pos, n, &step, &cp) != 0) return 0;
        pos += step;
    }
    return 1;
}

static int gemma_build_added_trie(gemma_model_t *m) {
    uint64_t total_bytes = 0;
    for (int32_t a = 0; a < m->n_added; a++) {
        if (m->added_entries[a].len > 0) total_bytes += (uint64_t)m->added_entries[a].len;
    }
    uint64_t max_nodes = total_bytes + 1u;
    if (max_nodes > (uint64_t)UINT32_MAX - 1u) return -1;

    gemma_tbuild_node_t *bn = (gemma_tbuild_node_t *)malloc((size_t)max_nodes * sizeof(*bn));
    gemma_tbuild_edge_t *be = (gemma_tbuild_edge_t *)malloc((size_t)(total_bytes > 0 ? total_bytes : 1u) * sizeof(*be));
    if (!bn || !be) {
        free(bn); free(be);
        return -1;
    }

    uint32_t n_nodes = 1u, n_edges = 0u;
    bn[0] = (gemma_tbuild_node_t){.match_id = -1, .match_flags = 0, .first_edge = UINT32_MAX, .edge_count = 0};

    for (int32_t a = 0; a < m->n_added; a++) {
        int32_t alen = m->added_entries[a].len;
        if (alen <= 0) continue;
        const uint8_t *s = m->added_bytes + m->added_entries[a].offset;
        uint32_t cur = 0u;
        for (int32_t k = 0; k < alen; k++) {
            uint8_t ch = s[k];
            uint32_t found = UINT32_MAX;
            for (uint32_t ei = bn[cur].first_edge; ei != UINT32_MAX; ei = be[ei].sibling) {
                if (be[ei].ch == ch) { found = be[ei].next_node; break; }
            }
            if (found == UINT32_MAX) {
                if (bn[cur].edge_count == UINT16_MAX) { free(bn); free(be); return -1; }
                uint32_t nid = n_nodes++;
                bn[nid] = (gemma_tbuild_node_t){.match_id = -1, .match_flags = 0, .first_edge = UINT32_MAX, .edge_count = 0};
                uint32_t eid = n_edges++;
                be[eid] = (gemma_tbuild_edge_t){.ch = ch, .next_node = nid, .sibling = bn[cur].first_edge};
                bn[cur].first_edge = eid;
                bn[cur].edge_count++;
                found = nid;
            }
            cur = found;
        }
        if (bn[cur].match_id < 0) {
            bn[cur].match_id    = m->added_entries[a].id;
            bn[cur].match_flags = m->added_entries[a].flags;
        }
    }

    gemma_trie_node_t *nodes = (gemma_trie_node_t *)malloc((size_t)n_nodes * sizeof(*nodes));
    gemma_trie_edge_t *edges = (gemma_trie_edge_t *)malloc((size_t)(n_edges > 0 ? n_edges : 1u) * sizeof(*edges));
    if (!nodes || !edges) {
        free(bn); free(be); free(nodes); free(edges);
        return -1;
    }

    uint32_t cursor = 0u;
    for (uint32_t u = 0; u < n_nodes; u++) {
        uint32_t start = cursor;
        uint16_t cnt = bn[u].edge_count;
        for (uint32_t ei = bn[u].first_edge; ei != UINT32_MAX; ei = be[ei].sibling) {
            edges[cursor++] = (gemma_trie_edge_t){.ch = be[ei].ch, .pad = {0, 0, 0}, .next_node = be[ei].next_node};
        }
        for (uint32_t i = 1u; i < cnt; i++) {
            gemma_trie_edge_t key = edges[start + i];
            uint32_t j = i;
            while (j > 0u && edges[start + j - 1u].ch > key.ch) {
                edges[start + j] = edges[start + j - 1u];
                j--;
            }
            edges[start + j] = key;
        }
        nodes[u] = (gemma_trie_node_t){
            .match_id = bn[u].match_id,
            .edge_start = start,
            .edge_count = cnt,
            .match_flags = bn[u].match_flags,
            .pad = 0,
        };
    }

    free(bn); free(be);
    m->trie_nodes   = nodes;
    m->trie_edges   = edges;
    m->trie_n_nodes = n_nodes;
    m->trie_n_edges = n_edges;
    return 0;
}

static int gemma_cmp_added_desc_len(const void *pa, const void *pb) {
    const gemma_added_entry_t *a = (const gemma_added_entry_t *)pa;
    const gemma_added_entry_t *b = (const gemma_added_entry_t *)pb;
    if (b->len != a->len) return (b->len > a->len) ? 1 : -1;
    if (a->id != b->id) return (a->id < b->id) ? -1 : 1;
    return 0;
}

/* ---- Model construction & accessors ---- */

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
) {
    if (!byte_fb_ids || !ascii_char_ids || sp_id < 0 || n_chars < 0 || n_merges < 0 || n_added < 0) {
        return NULL;
    }
    if (n_chars > 0 && (!char_cps || !char_ids)) return NULL;
    if (n_merges > 0 && (!merge_left || !merge_right || !merge_out)) return NULL;
    if (n_added > 0 && (!added_offsets || !added_ids)) return NULL;

    int64_t max_id = sp_id;
    for (int b = 0; b < 256; b++) {
        if (byte_fb_ids[b] < 0) return NULL;
        if (byte_fb_ids[b] > max_id) max_id = byte_fb_ids[b];
    }

    gemma_model_t *m = (gemma_model_t *)calloc(1, sizeof(gemma_model_t));
    if (!m) return NULL;

    memcpy(m->byte_fb_ids, byte_fb_ids, 256 * sizeof(int32_t));
    m->sp_id = sp_id;
    m->added_single_first = -1;

#if GEMMA_HAVE_X86_AVX2_TARGET
    __builtin_cpu_init();
    m->use_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    m->use_avx2 = 0;
#endif

    for (int c = 0; c < 128; c++) {
        if (c == ' ') {
            m->ascii_init_id[c] = sp_id;
        } else {
            m->ascii_init_id[c] = (ascii_char_ids[c] >= 0) ? ascii_char_ids[c] : byte_fb_ids[c];
        }
        if (m->ascii_init_id[c] > max_id) max_id = m->ascii_init_id[c];
    }
    m->nl_id = (nl_id >= 0 && nl_id != sp_id && nl_id == m->ascii_init_id['\n']) ? nl_id : -1;
    if (m->nl_id > max_id) max_id = m->nl_id;

    /* Build non-ASCII single-codepoint vocab hash table (always ensuring U+2581 -> sp_id is present). */
    uint64_t ccap = gemma_pow2_for_load75((uint64_t)n_chars + 1u);
    if (ccap == 0) { gemma_model_free(m); return NULL; }
    m->char_vocab = (gemma_char_slot_t *)calloc(ccap, sizeof(gemma_char_slot_t));
    if (!m->char_vocab) { gemma_model_free(m); return NULL; }
    m->char_mask = ccap - 1u;

    int saw_sp_cp = 0;
    for (int64_t i = 0; i < n_chars; i++) {
        uint32_t cp = char_cps[i];
        int32_t id = char_ids[i];
        if (cp < 0x80u || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu) || id < 0) continue;
        if (cp == 0x2581u) {
            saw_sp_cp = 1;
            id = sp_id;
        }
        if (id > max_id) max_id = id;
        uint64_t h = gemma_mix64((uint64_t)cp) & m->char_mask;
        while (m->char_vocab[h].cp != 0u && m->char_vocab[h].cp != cp) h = (h + 1u) & m->char_mask;
        m->char_vocab[h] = (gemma_char_slot_t){cp, id};
    }
    if (!saw_sp_cp) {
        uint64_t h = gemma_mix64(0x2581ULL) & m->char_mask;
        while (m->char_vocab[h].cp != 0u && m->char_vocab[h].cp != 0x2581u) h = (h + 1u) & m->char_mask;
        m->char_vocab[h] = (gemma_char_slot_t){0x2581u, sp_id};
    }

    for (int64_t r = 0; r < n_merges; r++) {
        if (merge_left[r] < 0 || merge_right[r] < 0 || merge_out[r] < 0) {
            gemma_model_free(m);
            return NULL;
        }
        if (merge_left[r]  > max_id) max_id = merge_left[r];
        if (merge_right[r] > max_id) max_id = merge_right[r];
        if (merge_out[r]   > max_id) max_id = merge_out[r];
    }

    /* Build deduplicated MergeMap (last rank wins on duplicate pairs). */
    uint64_t mcap = gemma_pow2_for_load75((uint64_t)n_merges);
    if (mcap == 0) { gemma_model_free(m); return NULL; }
    m->merge_mask = mcap - 1u;

    int has_dup = 0;
    if (max_id <= GEMMA_COMPACT_MAX_ID && n_merges <= GEMMA_COMPACT_MAX_RK) {
        m->cmerges = (uint64_t *)malloc(mcap * sizeof(uint64_t));
        if (!m->cmerges) { gemma_model_free(m); return NULL; }
        memset(m->cmerges, 0xff, mcap * sizeof(uint64_t));
        if (n_merges > 0) {
            m->merge_out = (int32_t *)malloc((size_t)n_merges * sizeof(int32_t));
            if (!m->merge_out) { gemma_model_free(m); return NULL; }
            memcpy(m->merge_out, merge_out, (size_t)n_merges * sizeof(int32_t));
        }
        for (int64_t r = 0; r < n_merges; r++) {
            uint64_t key_hi = ((uint64_t)(uint32_t)merge_left[r] << 44) | ((uint64_t)(uint32_t)merge_right[r] << 24);
            uint64_t h = gemma_mix64(key_hi) & m->merge_mask;
            while (m->cmerges[h] != UINT64_MAX && (m->cmerges[h] & 0xFFFFFFFFFF000000ULL) != key_hi) {
                h = (h + 1u) & m->merge_mask;
            }
            if (m->cmerges[h] != UINT64_MAX) has_dup = 1;
            m->cmerges[h] = key_hi | (uint64_t)(uint32_t)r;
        }
    } else {
        m->merges = (gemma_merge_entry_t *)malloc(mcap * sizeof(gemma_merge_entry_t));
        if (!m->merges) { gemma_model_free(m); return NULL; }
        memset(m->merges, 0xff, mcap * sizeof(gemma_merge_entry_t));
        for (int64_t r = 0; r < n_merges; r++) {
            uint64_t key = ((uint64_t)(uint32_t)merge_left[r] << 32) | (uint32_t)merge_right[r];
            uint64_t h = gemma_mix64(key) & m->merge_mask;
            while (m->merges[h].key != UINT64_MAX && m->merges[h].key != key) h = (h + 1u) & m->merge_mask;
            if (m->merges[h].key != UINT64_MAX) has_dup = 1;
            m->merges[h] = (gemma_merge_entry_t){key, (int32_t)r, merge_out[r]};
        }
    }

    /* Compute exact 128x128 pair-barrier matrix, fast-lower clique, and per-symbol flags. */
    if (max_id <= GEMMA_MAX_BARRIER_ID) {
        if (gemma_compute_barrier_tables(m, max_id + 1, merge_left, merge_right, merge_out, n_merges, has_dup) != 0) {
            gemma_model_free(m);
            return NULL;
        }
        m->use_barrier_cuts = 1;
    } else {
        m->use_barrier_cuts = 0;
        memset(m->ascii_can_merge, 1, sizeof(m->ascii_can_merge));
        memset(m->ascii_starts_fast_lower, 0, sizeof(m->ascii_starts_fast_lower));
        memset(m->ascii_can_precede_sp, 1, 128);
        memset(m->ascii_can_precede_nl, 1, 128);
    }

    /* Index added tokens. */
    if (n_added == 0) {
        m->added_mode = GEMMA_ADDED_MODE_NONE;
        return m;
    }

    int32_t total_added_bytes = added_offsets[n_added];
    if (total_added_bytes < 0 || (total_added_bytes > 0 && !added_bytes)) {
        gemma_model_free(m);
        return NULL;
    }
    m->added_bytes = (uint8_t *)malloc((size_t)total_added_bytes + 1u);
    m->added_entries = (gemma_added_entry_t *)calloc((size_t)n_added, sizeof(gemma_added_entry_t));
    if (!m->added_bytes || !m->added_entries) {
        gemma_model_free(m);
        return NULL;
    }
    if (total_added_bytes > 0) memcpy(m->added_bytes, added_bytes, (size_t)total_added_bytes);
    m->added_bytes[total_added_bytes] = 0;
    m->n_added = n_added;

    int all_plain_utf8 = 1;
    int distinct_first = 0;
    const uint8_t complex_flags = GEMMA_ADDED_FLAG_NORMALIZED | GEMMA_ADDED_FLAG_LSTRIP |
                                  GEMMA_ADDED_FLAG_RSTRIP | GEMMA_ADDED_FLAG_SINGLE_WORD;

    for (int32_t a = 0; a < n_added; a++) {
        int32_t off = added_offsets[a];
        int32_t end = added_offsets[a + 1];
        if (off < 0 || end < off || end > total_added_bytes) {
            gemma_model_free(m);
            return NULL;
        }
        int32_t alen = end - off;
        uint8_t fl = added_flags ? added_flags[a] : 0u;
        m->added_entries[a] = (gemma_added_entry_t){off, alen, added_ids[a], fl};

        if (fl & GEMMA_ADDED_FLAG_NORMALIZED) m->added_has_normalized = 1;
        if (alen == 0) continue;

        uint8_t first = m->added_bytes[off];
        if (!m->added_first[first]) {
            m->added_first[first] = 1;
            if (distinct_first < 2) m->added_trig[distinct_first] = first;
            distinct_first++;
            m->added_single_first = (distinct_first == 1) ? (int32_t)first : -1;
        }
        if ((fl & complex_flags) != 0 || !gemma_is_valid_utf8_buf(m->added_bytes + off, alen)) {
            all_plain_utf8 = 0;
        }
    }
    m->added_n_triggers = distinct_first;

    qsort(m->added_entries, (size_t)n_added, sizeof(gemma_added_entry_t), gemma_cmp_added_desc_len);

    if (all_plain_utf8 && distinct_first > 0) {
        m->added_mode = (gemma_build_added_trie(m) == 0) ? GEMMA_ADDED_MODE_INLINE : GEMMA_ADDED_MODE_FALLBACK;
    } else if (distinct_first == 0 && !m->added_has_normalized) {
        m->added_mode = GEMMA_ADDED_MODE_NONE;
    } else {
        m->added_mode = GEMMA_ADDED_MODE_FALLBACK;
    }

    return m;
}

void gemma_model_free(gemma_model_t *m) {
    if (!m) return;
    free(m->char_vocab);
    free(m->cmerges);
    free(m->merge_out);
    free(m->merges);
    free(m->sym_flags);
    free(m->vocab);
    free(m->vocab_arena);
    free(m->added_bytes);
    free(m->added_entries);
    free(m->trie_nodes);
    free(m->trie_edges);
    free(m);
}

int32_t gemma_model_added_mode(const gemma_model_t *m) { return m ? m->added_mode : GEMMA_ADDED_MODE_NONE; }
int32_t gemma_model_uses_avx2(const gemma_model_t *m)  { return m ? m->use_avx2 : 0; }
int32_t gemma_model_barrier_cuts_enabled(const gemma_model_t *m) { return m ? m->use_barrier_cuts : 0; }
int64_t gemma_model_ra_sp_count(const gemma_model_t *m) { return m ? m->ra_sp_count : 0; }
int64_t gemma_model_ra_nl_count(const gemma_model_t *m) { return m ? m->ra_nl_count : 0; }
uint64_t gemma_model_vocab_table_bytes(const gemma_model_t *m) {
    return (m && m->vocab) ? (m->vocab_mask + 1u) * sizeof(gemma_vocab_slot_t) : 0u;
}

void gemma_model_set_avx2(gemma_model_t *m, int32_t enable) {
    if (!m) return;
#if GEMMA_HAVE_X86_AVX2_TARGET
    if (enable) {
        __builtin_cpu_init();
        m->use_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
    } else {
        m->use_avx2 = 0;
    }
#else
    (void)enable;
    m->use_avx2 = 0;
#endif
}

void gemma_model_set_barrier_cuts(gemma_model_t *m, int32_t enable) {
    if (!m) return;
    m->use_barrier_cuts = (enable && m->sym_flags != NULL) ? 1 : 0;
}

void gemma_build_str_views(
    const uint8_t *data,
    const int64_t *starts,
    const int64_t *ends,
    int64_t        n_rows,
    gemma_str_t   *out_rows
) {
    for (int64_t r = 0; r < n_rows; r++) {
        out_rows[r].ptr = data + starts[r];
        out_rows[r].len = ends[r] - starts[r];
    }
}
#endif

GEMMA_CROSS_UNIT int gemma_is_self_ascii_token(
    const gemma_model_t *m, gemma_merge_scratch_t *sc, const uint8_t *p, int64_t n, int32_t want_id
);
GEMMA_CROSS_UNIT uint64_t gemma_pow2_for_load75(uint64_t n);

#if GEMMA_UNIT_HOLDS(4)
/* ---- Parallel ASCII VocabSlot builder (verified IS_SELF entries only) ---- */

typedef struct {
    const gemma_model_t *m;
    const uint8_t       *tokens;
    const int64_t       *offsets;
    const int32_t       *ids;
    uint8_t             *is_self;
    int64_t              start;
    int64_t              end;
    int32_t              err;
} gemma_self_task_t;

static void *gemma_verify_self_worker(void *arg) {
    gemma_self_task_t *task = (gemma_self_task_t *)arg;
    gemma_merge_scratch_t sc = {0};
    for (int64_t k = task->start; k < task->end; k++) {
        int64_t off = task->offsets[k];
        int64_t len = task->offsets[k + 1] - off;
        if (len < 2 || len > GEMMA_VOCAB_MAX_KEY_LEN) continue;
        int rc = gemma_is_self_ascii_token(task->m, &sc, task->tokens + off, len, task->ids[k]);
        if (rc < 0) {
            task->err = rc;
            break;
        }
        task->is_self[k] = (uint8_t)rc;
    }
    free(sc.symbols);
    free(sc.queue);
    return NULL;
}

int64_t gemma_model_build_ascii_vocab(
    gemma_model_t *m,
    const uint8_t *ascii_tokens,
    const int64_t *offsets,
    const int32_t *ids,
    int64_t        n_tokens,
    int32_t        n_threads
) {
    if (!m || n_tokens < 0 || (n_tokens > 0 && (!ascii_tokens || !offsets || !ids))) {
        return GEMMA_ERR_ARGS;
    }
    if (n_threads < 1) n_threads = 1;

    for (int64_t k = 0; k < n_tokens; k++) {
        if (offsets[k + 1] - offsets[k] < 0) return GEMMA_ERR_ARGS;
    }

    uint8_t *is_self = (uint8_t *)calloc(n_tokens > 0 ? (size_t)n_tokens : 1u, 1);
    if (!is_self) return GEMMA_ERR_NOMEM;

    int32_t use_threads = n_threads;
    int64_t max_useful = (n_tokens / 1024) + 1;
    if ((int64_t)use_threads > max_useful) use_threads = (int32_t)max_useful;
    if (use_threads < 1) use_threads = 1;

    int32_t verify_err = GEMMA_OK;
    if (use_threads == 1) {
        gemma_self_task_t task = {m, ascii_tokens, offsets, ids, is_self, 0, n_tokens, GEMMA_OK};
        gemma_verify_self_worker(&task);
        verify_err = task.err;
    } else {
        pthread_t         *ths = (pthread_t *)calloc((size_t)use_threads, sizeof(pthread_t));
        uint8_t           *st  = (uint8_t *)calloc((size_t)use_threads, 1);
        gemma_self_task_t *ts  = (gemma_self_task_t *)calloc((size_t)use_threads, sizeof(gemma_self_task_t));
        if (!ths || !st || !ts) {
            free(ths); free(st); free(ts); free(is_self);
            return GEMMA_ERR_NOMEM;
        }
        int64_t chunk = (n_tokens + use_threads - 1) / use_threads;
        for (int32_t t = 0; t < use_threads; t++) {
            int64_t s = (int64_t)t * chunk;
            int64_t e = s + chunk;
            if (s > n_tokens) s = n_tokens;
            if (e > n_tokens) e = n_tokens;
            ts[t] = (gemma_self_task_t){m, ascii_tokens, offsets, ids, is_self, s, e, GEMMA_OK};
        }
        for (int32_t t = 1; t < use_threads; t++) {
            st[t] = (pthread_create(&ths[t], NULL, gemma_verify_self_worker, &ts[t]) == 0) ? 1 : 0;
            if (!st[t]) gemma_verify_self_worker(&ts[t]);
        }
        gemma_verify_self_worker(&ts[0]);
        for (int32_t t = 1; t < use_threads; t++) {
            if (st[t]) pthread_join(ths[t], NULL);
            if (ts[t].err != GEMMA_OK && verify_err == GEMMA_OK) verify_err = ts[t].err;
        }
        if (ts[0].err != GEMMA_OK && verify_err == GEMMA_OK) verify_err = ts[0].err;
        free(ths); free(st); free(ts);
    }
    if (verify_err != GEMMA_OK) {
        free(is_self);
        return verify_err;
    }

    uint64_t n_self_entries = 0, max_arena_bytes = 0;
    for (int64_t k = 0; k < n_tokens; k++) {
        int64_t len = offsets[k + 1] - offsets[k];
        if (len >= 2 && len <= GEMMA_VOCAB_MAX_KEY_LEN && is_self[k]) {
            n_self_entries++;
            if (len > GEMMA_L1_KEY_MAX) max_arena_bytes += (uint64_t)len;
        }
    }
    if (max_arena_bytes > (uint64_t)UINT32_MAX) {
        free(is_self);
        return GEMMA_ERR_NOMEM;
    }

    uint64_t vcap = gemma_pow2_for_load75(n_self_entries);
    if (vcap == 0) { free(is_self); return GEMMA_ERR_NOMEM; }
    gemma_vocab_slot_t *vtbl = (gemma_vocab_slot_t *)calloc(vcap, sizeof(gemma_vocab_slot_t));
    /* +16 zero padding bytes allow safe 16-byte register compares on 9..16B keys at the end of the arena. */
    uint8_t *arena = (uint8_t *)calloc((size_t)(max_arena_bytes + 16u), 1);
    if (!vtbl || !arena) {
        free(vtbl); free(arena); free(is_self);
        return GEMMA_ERR_NOMEM;
    }

    const uint8_t *tok_end = n_tokens > 0 ? (ascii_tokens + offsets[n_tokens]) : ascii_tokens;
    uint64_t vmask = vcap - 1u;
    uint64_t arena_used = 0;
    int64_t n_self_stored = 0;

    for (int64_t k = 0; k < n_tokens; k++) {
        int64_t off = offsets[k];
        int64_t len = offsets[k + 1] - off;
        if (len < 2 || len > GEMMA_VOCAB_MAX_KEY_LEN || !is_self[k]) continue;

        const uint8_t *p = ascii_tokens + off;
        if (len <= GEMMA_L1_KEY_MAX) {
            uint64_t key = gemma_load_key8(p, len, tok_end);
            uint64_t h = gemma_hash_u64(key, (uint32_t)len);
            for (uint64_t slot = h & vmask;; slot = (slot + 1u) & vmask) {
                uint32_t meta = vtbl[slot].meta;
                if (meta == 0) {
                    vtbl[slot].u.inline_bytes = key;
                    vtbl[slot].id             = (uint32_t)ids[k];
                    vtbl[slot].meta           = (uint32_t)len | GEMMA_VOCAB_META_IS_SELF;
                    n_self_stored++;
                    break;
                }
                if ((meta & GEMMA_VOCAB_LEN_MASK) == (uint32_t)len && vtbl[slot].u.inline_bytes == key) break;
            }
        } else {
            uint64_t h;
            if (len <= GEMMA_L2_KEY_MAX) {
                uint64_t k0 = gemma_load_key8(p, 8, tok_end);
                uint64_t k1 = gemma_load_key8(p + 8, len - 8, tok_end);
                h = gemma_hash_u128(k0, k1, (uint32_t)len);
            } else {
                h = gemma_hash_bytes_long(p, len);
            }
            uint32_t h32 = (uint32_t)(h >> 32);
            for (uint64_t slot = h & vmask;; slot = (slot + 1u) & vmask) {
                uint32_t meta = vtbl[slot].meta;
                if (meta == 0) {
                    uint32_t aoff = (uint32_t)arena_used;
                    memcpy(arena + aoff, p, (size_t)len);
                    arena_used += (uint64_t)len;
                    vtbl[slot].u.ext.arena_off = aoff;
                    vtbl[slot].u.ext.hash32    = h32;
                    vtbl[slot].id              = (uint32_t)ids[k];
                    vtbl[slot].meta            = (uint32_t)len | GEMMA_VOCAB_META_IS_SELF;
                    n_self_stored++;
                    break;
                }
                if ((meta & GEMMA_VOCAB_LEN_MASK) == (uint32_t)len &&
                    vtbl[slot].u.ext.hash32 == h32 &&
                    memcmp(arena + vtbl[slot].u.ext.arena_off, p, (size_t)len) == 0) {
                    break;
                }
            }
        }
    }

    free(is_self);
    free(m->vocab);
    free(m->vocab_arena);
    m->vocab            = vtbl;
    m->vocab_mask       = vmask;
    m->vocab_arena      = arena;
    m->vocab_arena_size = arena_used;
    return n_self_stored;
}

#endif

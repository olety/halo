/* What: Exact SentencePiece-style BPE encoder core (C11) for google/gemma-4-26B-A4B-it.
 * Why: Implements Gemma 4's Replace(" "->"▁") normalizer, unsplit BPE with byte_fallback (<0xNN>),
 *      and LeftmostLongest added-token trie in native C, accelerated by a provably exact
 *      merge-barrier cut that unlocks our 128 KiB per-thread L1 inline cache and 4 MiB VocabSlot
 *      table on word pieces with zero approximation.
 * Invariant: Output token IDs are bit-identical to tokenizers 0.23.1's encode_batch_fast
 *            (add_special_tokens=False) for every non-fallback row. Barrier cuts at sp_id ("▁")
 *            and nl_id ("\n") fire ONLY when prev_sym is proven absent from RightAnc(DirectLeft(target))
 *            over the live MergeMap, so Word::merge_all produces identical merges and tie-breaks.
 *            Invalid RFC 3629 UTF-8 rewinds cleanly and sets GEMMA_FB_INVALID_UTF8.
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
#define GEMMA_HAVE_X86_AVX2_TARGET 1
#else
#define GEMMA_HAVE_X86_AVX2_TARGET 0
#endif

/* The file compiles whole, or as units compiled at once and linked (GEMMA_UNITS, one bit per unit): 1 the encode
 * path, 2 the chunk dispatcher and its workers, 3 the model build and its accessors, 4 the vocabulary's self-check.
 * The two functions a unit calls in another are hidden, not static, in a unit build; the whole file is as before. */
#ifndef GEMMA_UNITS
#define GEMMA_UNITS 0
#endif
#define GEMMA_UNIT_HOLDS(u) (GEMMA_UNITS == 0 || ((GEMMA_UNITS >> (u)) & 1))
#if GEMMA_UNITS == 0
#define GEMMA_CROSS_UNIT static
#else
#define GEMMA_CROSS_UNIT __attribute__((visibility("hidden")))
#endif

/* ---- 128 KiB per-thread direct-mapped 16-byte inline multi-token cache ---- */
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

typedef struct {
    uint64_t packed_key;
    uint64_t payload;
} gemma_l1_slot_t;

_Static_assert(sizeof(gemma_l1_slot_t) == 16, "gemma_l1_slot_t must be 16 bytes");
_Static_assert(sizeof(gemma_l1_slot_t) * GEMMA_L1_CACHE_SLOTS == 131072, "L1 cache must be 128 KiB");

/* ---- Per-thread direct-mapped piece cache: an exact BPE result the L1 cannot hold (more than 3 ids, or a piece of 9
 * to 32 bytes), keyed by the piece's own bytes. A piece is cut at merge barriers, so its ids depend on its bytes alone;
 * a slot is filled only from the merge's uncut result and compared on every byte before it is used. ---- */
#define GEMMA_PIECE_CACHE_BITS  14u
#define GEMMA_PIECE_CACHE_SLOTS (1u << GEMMA_PIECE_CACHE_BITS)
#define GEMMA_PIECE_KEY_MAX     32
#define GEMMA_PIECE_TOK_MAX     14
/* Ids a merge reports back to its caller for caching: as many as the piece cache holds. */
#define GEMMA_CAPTURE_TOK_MAX   GEMMA_PIECE_TOK_MAX

typedef struct {
    uint64_t hash;
    uint8_t  len;  /* 0: an empty slot */
    uint8_t  ntok;
    uint8_t  key[GEMMA_PIECE_KEY_MAX];
    int32_t  toks[GEMMA_PIECE_TOK_MAX];
} gemma_piece_slot_t;

/* ---- Shared compact 16-byte ASCII VocabSlot table with verified is_self bit ---- */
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

/* ---- Merge hash table & BPE Word::merge_all structures ---- */
#define GEMMA_STACK_MERGE_MAX 128
#define GEMMA_MAX_SEG_SYMS    (INT32_MAX / 4)
#define GEMMA_MAX_BARRIER_ID  4000000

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

    /* Live deduplicated MergeMap. */
    gemma_merge_entry_t *merges;
    uint64_t             merge_mask;

    /* Exact barrier-cut bitsets: bit `sym` is 1 iff `sym` in RA(target), so cut before target is unsafe. */
    uint8_t             *ra_sp;
    uint8_t             *ra_nl;
    int64_t              ra_bits;            /* max_token_id + 1 */
    int64_t              ra_sp_count;
    int64_t              ra_nl_count;
    uint8_t              ascii_can_precede_sp[128];
    uint8_t              ascii_can_precede_nl[128];

    /* Shared compact ASCII-piece VocabSlot table (with verified is_self bit). */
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

/* ---- Per-thread worker scratch (64-byte aligned) ---- */
struct gemma_worker {
    gemma_l1_slot_t       cache[GEMMA_L1_CACHE_SLOTS]; /* 128 KiB direct-mapped L1 inline cache */
    gemma_piece_slot_t   *pieces;                      /* GEMMA_PIECE_CACHE_SLOTS slots, or NULL: no piece cache */
    gemma_symbol_t       *symbols;
    int64_t               symbols_cap;
    gemma_queued_merge_t *queue;
    int64_t               queue_cap;
    int32_t              *seg_syms;
    int64_t               seg_syms_cap;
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

static inline int gemma_ra_has(const uint8_t *bits, int64_t n_bits, int32_t sym) {
    if (!bits || sym < 0 || (int64_t)sym >= n_bits) return 1; /* conservative if out of range */
    return (bits[(uint32_t)sym >> 3] >> ((uint32_t)sym & 7u)) & 1;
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

/* ---- Direct output sink helpers ---- */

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

/* ---- Exact BPE Word::merge_all over arbitrary initial symbol arrays ---- */

static inline const gemma_merge_entry_t *gemma_find_merge(const gemma_model_t *m, int32_t left, int32_t right) {
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint64_t mask = m->merge_mask;
    const gemma_merge_entry_t *tbl = m->merges;
    for (uint64_t h = gemma_mix64(key) & mask;; h = (h + 1u) & mask) {
        uint64_t k = tbl[h].key;
        if (k == key) return &tbl[h];
        if (k == UINT64_MAX) return NULL;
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
    const gemma_merge_entry_t *e = gemma_find_merge(m, left, right);
    if (e) gemma_heap_push(q, qn, (gemma_queued_merge_t){e->rank, pos, e->merged});
}

static int gemma_worker_ensure_merge_scratch(gemma_worker_t *w, int64_t n) {
    if (n > w->symbols_cap) {
        int64_t cap = w->symbols_cap ? w->symbols_cap : 256;
        while (cap < n) cap *= 2;
        gemma_symbol_t *s = (gemma_symbol_t *)realloc(w->symbols, (size_t)cap * sizeof(gemma_symbol_t));
        if (!s) return GEMMA_ERR_NOMEM;
        w->symbols = s;
        w->symbols_cap = cap;
    }
    int64_t q_need = 3 * n;
    if (q_need > w->queue_cap) {
        int64_t cap = w->queue_cap ? w->queue_cap : 1024;
        while (cap < q_need) cap *= 2;
        gemma_queued_merge_t *q = (gemma_queued_merge_t *)realloc(w->queue, (size_t)cap * sizeof(gemma_queued_merge_t));
        if (!q) return GEMMA_ERR_NOMEM;
        w->queue = q;
        w->queue_cap = cap;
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

/* Exact Word::merge_all on an explicit initial symbol array init_syms[0..n). */
static int gemma_merge_syms(
    const gemma_model_t *m,
    gemma_worker_t      *w,
    gemma_row_sink_t    *sink,
    const int32_t       *init_syms,
    int64_t              n
) {
    if (n <= 0) return 0;
    if (n == 1) return gemma_sink_push1(sink, init_syms[0]);
    if (n == 2) {
        int32_t a = init_syms[0], b = init_syms[1];
        const gemma_merge_entry_t *e = gemma_find_merge(m, a, b);
        if (e) return gemma_sink_push1(sink, e->merged);
        int32_t toks[2] = {a, b};
        return gemma_sink_push_small(sink, toks, 2);
    }

    gemma_symbol_t       sym_stack[GEMMA_STACK_MERGE_MAX];
    gemma_queued_merge_t q_stack[3 * GEMMA_STACK_MERGE_MAX];
    gemma_symbol_t       *s;
    gemma_queued_merge_t *q;

    if (n <= GEMMA_STACK_MERGE_MAX) {
        s = sym_stack;
        q = q_stack;
    } else {
        if (gemma_worker_ensure_merge_scratch(w, n) != GEMMA_OK) {
            sink->err = GEMMA_ERR_NOMEM;
            return -1;
        }
        s = w->symbols;
        q = w->queue;
    }

    for (int64_t i = 0; i < n; i++) {
        s[i].id   = init_syms[i];
        s[i].prev = (int32_t)(i - 1);
        s[i].next = (i + 1 < n) ? (int32_t)(i + 1) : -1;
        s[i].len  = 1;
    }
    int64_t qn = 0;
    for (int64_t i = 0; i + 1 < n; i++) {
        gemma_try_push_merge(m, q, &qn, (int32_t)i, s[i].id, s[i + 1].id);
    }
    while (qn > 0) {
        gemma_queued_merge_t top = gemma_heap_pop(q, &qn);
        gemma_symbol_t *cur = &s[top.pos];
        if (cur->len == 0 || cur->next == -1) continue;
        gemma_symbol_t *right = &s[cur->next];
        const gemma_merge_entry_t *e = gemma_find_merge(m, cur->id, right->id);
        if (!e || e->merged != top.merged) continue;
        cur->id   = top.merged;
        cur->len += right->len;
        cur->next = right->next;
        right->len = 0;
        if (cur->next != -1) s[cur->next].prev = top.pos;
        if (cur->prev != -1) gemma_try_push_merge(m, q, &qn, cur->prev, s[cur->prev].id, cur->id);
        if (cur->next != -1) gemma_try_push_merge(m, q, &qn, top.pos, cur->id, s[cur->next].id);
    }

    for (int32_t idx = 0; idx != -1; idx = s[idx].next) {
        if (gemma_sink_push1(sink, s[idx].id) != 0) return -1;
    }
    return 0;
}

/* Exact Word::merge_all on pure-ASCII raw bytes p[0..n) (mapping b -> m->ascii_init_id[b], where
 * ' ' -> sp_id), capturing up to GEMMA_CAPTURE_TOK_MAX tokens (and counting one more when there are more) for the
 * L1 and piece caches. */
static int gemma_merge_ascii_core(
    const gemma_model_t *m,
    gemma_worker_t      *w,
    gemma_row_sink_t    *sink,
    const uint8_t       *p,
    int64_t              n,
    int32_t              cap_toks[GEMMA_CAPTURE_TOK_MAX],
    int32_t             *cap_ntok
) {
    if (n == 2) {
        int32_t a = m->ascii_init_id[p[0]];
        int32_t b = m->ascii_init_id[p[1]];
        const gemma_merge_entry_t *e = gemma_find_merge(m, a, b);
        if (e) {
            cap_toks[0] = e->merged;
            *cap_ntok = 1;
            return gemma_sink_push1(sink, e->merged);
        }
        cap_toks[0] = a; cap_toks[1] = b;
        *cap_ntok = 2;
        return gemma_sink_push_small(sink, cap_toks, 2);
    }
    if (n == 3) {
        int32_t a = m->ascii_init_id[p[0]];
        int32_t b = m->ascii_init_id[p[1]];
        int32_t c = m->ascii_init_id[p[2]];
        const gemma_merge_entry_t *e0 = gemma_find_merge(m, a, b);
        const gemma_merge_entry_t *e1 = gemma_find_merge(m, b, c);
        if (!e0 && !e1) {
            cap_toks[0] = a; cap_toks[1] = b; cap_toks[2] = c;
            *cap_ntok = 3;
            return gemma_sink_push_small(sink, cap_toks, 3);
        }
        if (e0 && (!e1 || e0->rank <= e1->rank)) {
            const gemma_merge_entry_t *e2 = gemma_find_merge(m, e0->merged, c);
            if (e2) {
                cap_toks[0] = e2->merged;
                *cap_ntok = 1;
                return gemma_sink_push1(sink, e2->merged);
            }
            cap_toks[0] = e0->merged; cap_toks[1] = c;
            *cap_ntok = 2;
            return gemma_sink_push_small(sink, cap_toks, 2);
        } else {
            const gemma_merge_entry_t *e2 = gemma_find_merge(m, a, e1->merged);
            if (e2) {
                cap_toks[0] = e2->merged;
                *cap_ntok = 1;
                return gemma_sink_push1(sink, e2->merged);
            }
            cap_toks[0] = a; cap_toks[1] = e1->merged;
            *cap_ntok = 2;
            return gemma_sink_push_small(sink, cap_toks, 2);
        }
    }

    gemma_symbol_t       sym_stack[GEMMA_STACK_MERGE_MAX];
    gemma_queued_merge_t q_stack[3 * GEMMA_STACK_MERGE_MAX];
    gemma_symbol_t       *s;
    gemma_queued_merge_t *q;

    if (n <= GEMMA_STACK_MERGE_MAX) {
        s = sym_stack;
        q = q_stack;
    } else {
        if (gemma_worker_ensure_merge_scratch(w, n) != GEMMA_OK) {
            sink->err = GEMMA_ERR_NOMEM;
            return -1;
        }
        s = w->symbols;
        q = w->queue;
    }

    for (int64_t i = 0; i < n; i++) {
        s[i].id   = m->ascii_init_id[p[i]];
        s[i].prev = (int32_t)(i - 1);
        s[i].next = (i + 1 < n) ? (int32_t)(i + 1) : -1;
        s[i].len  = 1;
    }
    int64_t qn = 0;
    for (int64_t i = 0; i + 1 < n; i++) {
        gemma_try_push_merge(m, q, &qn, (int32_t)i, s[i].id, s[i + 1].id);
    }
    while (qn > 0) {
        gemma_queued_merge_t top = gemma_heap_pop(q, &qn);
        gemma_symbol_t *cur = &s[top.pos];
        if (cur->len == 0 || cur->next == -1) continue;
        gemma_symbol_t *right = &s[cur->next];
        const gemma_merge_entry_t *e = gemma_find_merge(m, cur->id, right->id);
        if (!e || e->merged != top.merged) continue;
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
        if (ntok < GEMMA_CAPTURE_TOK_MAX) cap_toks[ntok] = id;
        if (ntok <= GEMMA_CAPTURE_TOK_MAX) ntok++;
        if (gemma_sink_push1(sink, id) != 0) return -1;
    }
    *cap_ntok = ntok;
    return 0;
}

GEMMA_CROSS_UNIT int gemma_is_self_ascii_token(
    const gemma_model_t *m, gemma_worker_t *w, const uint8_t *p, int64_t n, int32_t want_id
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
    int32_t cap_toks[GEMMA_CAPTURE_TOK_MAX];
    int32_t cap_ntok = 0;
    int rc = gemma_merge_ascii_core(m, w, &sink, p, n, cap_toks, &cap_ntok);
    if (rc != 0) return sink.err;
    return (sink.uncut_len == 1 && out_buf[0] == want_id) ? 1 : 0;
}

/* Hot path for pure-ASCII pieces (every byte < 0x80): L1 cache -> VocabSlot -> piece cache -> exact BPE. */
static inline int gemma_emit_ascii_piece(
    const gemma_model_t *m,
    gemma_worker_t      *w,
    gemma_row_sink_t    *sink,
    const uint8_t       *p,
    int64_t              n,
    const uint8_t       *row_end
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
            int32_t ntok = (int32_t)((payload >> GEMMA_L1_NTOK_SHIFT) & GEMMA_L1_NTOK_MASK);
            int32_t toks[3];
            toks[0] = (int32_t)((payload >> GEMMA_L1_TOK0_SHIFT) & GEMMA_L1_TOK20_MASK);
            if (ntok >= 2) toks[1] = (int32_t)((payload >> GEMMA_L1_TOK1_SHIFT) & GEMMA_L1_TOK20_MASK);
            if (ntok == 3) toks[2] = (int32_t)(payload >> GEMMA_L1_TOK2_SHIFT);
            return gemma_sink_push_small(sink, toks, ntok);
        }

        if (__builtin_expect(m->vocab != NULL, 1)) {
            uint64_t vmask = m->vocab_mask;
            const gemma_vocab_slot_t *vtbl = m->vocab;
            for (uint64_t k = h & vmask;; k = (k + 1u) & vmask) {
                uint32_t meta = vtbl[k].meta;
                if (meta == 0) break;
                if ((meta & GEMMA_VOCAB_LEN_MASK) == (uint32_t)n && vtbl[k].u.inline_bytes == key) {
                    if (meta & GEMMA_VOCAB_META_IS_SELF) {
                        int32_t id = (int32_t)vtbl[k].id;
                        if (gemma_l1_can_pack(1, &id)) {
                            l1->packed_key = key;
                            l1->payload    = gemma_l1_pack((uint32_t)n, 1, &id);
                        }
                        return gemma_sink_push1(sink, id);
                    }
                    break;
                }
            }
        }

        gemma_piece_slot_t *slot = gemma_piece_slot(w, h);
        if (gemma_piece_hit(slot, h, p, n)) return gemma_sink_push_many(sink, slot->toks, slot->ntok);
        int32_t cap_toks[GEMMA_CAPTURE_TOK_MAX];
        int32_t cap_ntok = 0;
        if (gemma_merge_ascii_core(m, w, sink, p, n, cap_toks, &cap_ntok) != 0) return -1;
        if (gemma_l1_can_pack(cap_ntok, cap_toks)) {
            l1->packed_key = key;
            l1->payload    = gemma_l1_pack((uint32_t)n, cap_ntok, cap_toks);
        } else {
            gemma_piece_store(slot, h, p, n, cap_toks, cap_ntok);
        }
        return 0;
    }

    uint64_t h = n <= GEMMA_VOCAB_MAX_KEY_LEN ? gemma_hash_bytes_long(p, n) : 0;  /* no table keys a longer piece */
    if (n <= GEMMA_VOCAB_MAX_KEY_LEN && m->vocab != NULL) {
        uint32_t h32 = (uint32_t)(h >> 32);
        uint64_t vmask = m->vocab_mask;
        const gemma_vocab_slot_t *vtbl = m->vocab;
        for (uint64_t k = h & vmask;; k = (k + 1u) & vmask) {
            uint32_t meta = vtbl[k].meta;
            if (meta == 0) break;
            if ((meta & GEMMA_VOCAB_LEN_MASK) == (uint32_t)n && vtbl[k].u.ext.hash32 == h32 &&
                memcmp(m->vocab_arena + vtbl[k].u.ext.arena_off, p, (size_t)n) == 0) {
                if (meta & GEMMA_VOCAB_META_IS_SELF) {
                    return gemma_sink_push1(sink, (int32_t)vtbl[k].id);
                }
                break;
            }
        }
    }

    gemma_piece_slot_t *slot = n <= GEMMA_PIECE_KEY_MAX ? gemma_piece_slot(w, h) : NULL;
    if (gemma_piece_hit(slot, h, p, n)) return gemma_sink_push_many(sink, slot->toks, slot->ntok);
    int32_t cap_toks[GEMMA_CAPTURE_TOK_MAX];
    int32_t cap_ntok = 0;
    int rc = gemma_merge_ascii_core(m, w, sink, p, n, cap_toks, &cap_ntok);
    if (rc != 0) return rc;
    gemma_piece_store(slot, h, p, n, cap_toks, cap_ntok);
    return 0;
}

/* ---- Strict RFC 3629 UTF-8 decoder ---- */

#endif

#if GEMMA_UNIT_HOLDS(1) || GEMMA_UNIT_HOLDS(3)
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

/* ---- Added-token matching (flat sorted-edge UTF-8 trie, LeftmostLongest) ---- */

#endif

#if GEMMA_UNIT_HOLDS(1)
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

/* ---- Segment encoders (pure-ASCII fast path + full Unicode with exact barrier cuts) ---- */

static int gemma_encode_segment_ascii(
    const gemma_model_t *m,
    gemma_worker_t      *w,
    gemma_row_sink_t    *sink,
    const uint8_t       *seg,
    int64_t              seg_len,
    uint8_t             *fb_reason
) {
    if (seg_len <= 0) return 0;
    const uint8_t *seg_end = seg + seg_len;
    if (!m->use_barrier_cuts) {
        if (__builtin_expect(seg_len > GEMMA_MAX_SEG_SYMS, 0)) {
            *fb_reason = GEMMA_FB_WORD_TOO_LONG;
            return 1;
        }
        return gemma_emit_ascii_piece(m, w, sink, seg, seg_len, seg_end);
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
        if (gemma_emit_ascii_piece(m, w, sink, seg + i, j - i, seg_end) != 0) return -1;
        i = j;
    }
    return 0;
}

static int gemma_encode_segment_unicode(
    const gemma_model_t *m,
    gemma_worker_t      *w,
    gemma_row_sink_t    *sink,
    const uint8_t       *seg,
    int64_t              seg_len,
    uint8_t             *fb_reason
) {
    if (seg_len <= 0) return 0;
    const uint8_t *seg_end = seg + seg_len;

    int64_t piece_start = 0;
    int     piece_has_any = 0;
    int     piece_is_ascii = 1;
    int64_t sym_len = 0;
    int32_t prev_sym = -1;

    for (int64_t pos = 0; pos < seg_len;) {
        int64_t step = 0;
        uint32_t cp = 0;
        if (__builtin_expect(gemma_decode_utf8(seg, pos, seg_len, &step, &cp) != 0, 0)) {
            *fb_reason = GEMMA_FB_INVALID_UTF8;
            return 1;
        }

        int32_t cur_syms[4];
        int32_t n_cur = 0;
        if (step == 1) {
            cur_syms[0] = m->ascii_init_id[cp];
            n_cur = 1;
        } else {
            int32_t cid = gemma_find_char_vocab(m, cp);
            if (cid >= 0) {
                cur_syms[0] = cid;
                n_cur = 1;
            } else {
                for (int64_t b = 0; b < step; b++) {
                    cur_syms[b] = m->byte_fb_ids[seg[pos + b]];
                }
                n_cur = (int32_t)step;
            }
        }

        /* Exact Merge-Barrier Cut check before cur_syms[0]. */
        if (piece_has_any && m->use_barrier_cuts) {
            int32_t s0 = cur_syms[0];
            int can_cut = (s0 == m->sp_id && !gemma_ra_has(m->ra_sp, m->ra_bits, prev_sym)) ||
                          (m->nl_id >= 0 && s0 == m->nl_id && !gemma_ra_has(m->ra_nl, m->ra_bits, prev_sym));
            if (can_cut) {
                if (piece_is_ascii) {
                    int64_t plen = pos - piece_start;
                    if (__builtin_expect(plen > GEMMA_MAX_SEG_SYMS, 0)) {
                        *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                        return 1;
                    }
                    if (gemma_emit_ascii_piece(m, w, sink, seg + piece_start, plen, seg_end) != 0) return -1;
                } else {
                    if (__builtin_expect(sym_len > GEMMA_MAX_SEG_SYMS, 0)) {
                        *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                        return 1;
                    }
                    if (gemma_merge_syms(m, w, sink, w->seg_syms, sym_len) != 0) return -1;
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

        /* Transition from pure-ASCII piece to non-ASCII symbol buffer, if needed. */
        if (piece_is_ascii) {
            int64_t ascii_prefix = pos - piece_start;
            if (gemma_worker_ensure_seg_syms(w, ascii_prefix + n_cur) != GEMMA_OK) {
                sink->err = GEMMA_ERR_NOMEM;
                return -1;
            }
            for (int64_t k = 0; k < ascii_prefix; k++) {
                w->seg_syms[k] = m->ascii_init_id[seg[piece_start + k]];
            }
            sym_len = ascii_prefix;
            piece_is_ascii = 0;
        } else {
            if (gemma_worker_ensure_seg_syms(w, sym_len + n_cur) != GEMMA_OK) {
                sink->err = GEMMA_ERR_NOMEM;
                return -1;
            }
        }

        for (int32_t j = 0; j < n_cur; j++) {
            w->seg_syms[sym_len++] = cur_syms[j];
        }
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
            if (gemma_emit_ascii_piece(m, w, sink, seg + piece_start, plen, seg_end) != 0) return -1;
        } else {
            if (__builtin_expect(sym_len > GEMMA_MAX_SEG_SYMS, 0)) {
                *fb_reason = GEMMA_FB_WORD_TOO_LONG;
                return 1;
            }
            if (gemma_merge_syms(m, w, sink, w->seg_syms, sym_len) != 0) return -1;
        }
    }
    return 0;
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
        return is_ascii ? gemma_encode_segment_ascii(m, w, sink, ptr, len, fb_reason)
                        : gemma_encode_segment_unicode(m, w, sink, ptr, len, fb_reason);
    }

    /* Scan raw row left-to-right for LeftmostLongest added-token matches before Replace(" "->"▁"). */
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
                    int rc = is_ascii
                        ? gemma_encode_segment_ascii(m, w, sink, ptr + seg_start, p - seg_start, fb_reason)
                        : gemma_encode_segment_unicode(m, w, sink, ptr + seg_start, p - seg_start, fb_reason);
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
        return is_ascii
            ? gemma_encode_segment_ascii(m, w, sink, ptr + seg_start, len - seg_start, fb_reason)
            : gemma_encode_segment_unicode(m, w, sink, ptr + seg_start, len - seg_start, fb_reason);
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
/* ---- Multi-thread chunk dispatcher ---- */

typedef struct {
    const gemma_model_t       *m;
    const gemma_str_t         *rows;
    const gemma_encode_opts_t *opts;
    gemma_chunk_out_t         *chunks;
    int32_t                    n_chunks;
    atomic_int                 next_chunk;
} gemma_batch_ctx_t;

typedef struct {
    gemma_batch_ctx_t *ctx;
    gemma_worker_t    *worker;
} gemma_thread_arg_t;

static void *gemma_chunk_worker_main(void *arg) {
    gemma_thread_arg_t *ta = (gemma_thread_arg_t *)arg;
    gemma_batch_ctx_t *ctx = ta->ctx;
    gemma_worker_t *w = ta->worker;
    for (;;) {
        int32_t idx = atomic_fetch_add_explicit(&ctx->next_chunk, 1, memory_order_relaxed);
        if (idx >= ctx->n_chunks) break;
        gemma_encode_range(ctx->m, w, ctx->rows, ctx->opts, &ctx->chunks[idx]);
    }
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
    gemma_worker_t **owned = NULL;
    gemma_worker_t *const *wlist = workers;

    if (!wlist) {
        owned = (gemma_worker_t **)calloc((size_t)active, sizeof(gemma_worker_t *));
        if (!owned) return GEMMA_ERR_NOMEM;
        for (int32_t t = 0; t < active; t++) {
            owned[t] = gemma_worker_create();
            if (!owned[t]) {
                for (int32_t j = 0; j < t; j++) gemma_worker_free(owned[j]);
                free(owned);
                return GEMMA_ERR_NOMEM;
            }
            if (!opts->use_piece_cache) {
                free(owned[t]->pieces);
                owned[t]->pieces = NULL;
            }
        }
        wlist = owned;
    } else {
        for (int32_t t = 0; t < active; t++) {
            if (!wlist[t]) return GEMMA_ERR_ARGS;
        }
    }

    if (active == 1) {
        int32_t first_err = GEMMA_OK;
        for (int32_t c = 0; c < n_chunks; c++) {
            int32_t rc = gemma_encode_range(m, wlist[0], rows, opts, &chunks[c]);
            if (rc != GEMMA_OK && first_err == GEMMA_OK) first_err = rc;
        }
        if (owned) {
            gemma_worker_free(owned[0]);
            free(owned);
        }
        return first_err;
    }

    gemma_batch_ctx_t ctx = {
        .m = m, .rows = rows, .opts = opts, .chunks = chunks, .n_chunks = n_chunks,
    };
    atomic_init(&ctx.next_chunk, 0);

    pthread_t *threads = (pthread_t *)calloc((size_t)active, sizeof(pthread_t));
    uint8_t   *started = (uint8_t *)calloc((size_t)active, 1);
    gemma_thread_arg_t *targs = (gemma_thread_arg_t *)calloc((size_t)active, sizeof(gemma_thread_arg_t));
    if (!threads || !started || !targs) {
        free(threads); free(started); free(targs);
        if (owned) {
            for (int32_t t = 0; t < active; t++) gemma_worker_free(owned[t]);
            free(owned);
        }
        return GEMMA_ERR_NOMEM;
    }

    for (int32_t t = 0; t < active; t++) {
        targs[t].ctx    = &ctx;
        targs[t].worker = wlist[t];
    }
    for (int32_t t = 1; t < active; t++) {
        started[t] = (pthread_create(&threads[t], NULL, gemma_chunk_worker_main, &targs[t]) == 0) ? 1 : 0;
    }
    gemma_chunk_worker_main(&targs[0]);
    for (int32_t t = 1; t < active; t++) {
        if (started[t]) pthread_join(threads[t], NULL);
    }

    free(threads); free(started); free(targs);
    if (owned) {
        for (int32_t t = 0; t < active; t++) gemma_worker_free(owned[t]);
        free(owned);
    }

    int32_t first_err = GEMMA_OK;
    for (int32_t c = 0; c < n_chunks; c++) {
        if (chunks[c].status != GEMMA_OK && first_err == GEMMA_OK) first_err = chunks[c].status;
    }
    return first_err;
}

/* ---- Worker lifecycle ---- */

gemma_worker_t *gemma_worker_create(void) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, sizeof(gemma_worker_t)) != 0 || !ptr) return NULL;
    memset(ptr, 0, sizeof(gemma_worker_t));
    gemma_worker_t *w = (gemma_worker_t *)ptr;
    w->pieces = (gemma_piece_slot_t *)calloc(GEMMA_PIECE_CACHE_SLOTS, sizeof(gemma_piece_slot_t));  /* NULL: no cache */
    return w;
}

void gemma_worker_reset_cache(gemma_worker_t *w) {
    if (!w) return;
    memset(w->cache, 0, sizeof(w->cache));
    if (w->pieces) memset(w->pieces, 0, (size_t)GEMMA_PIECE_CACHE_SLOTS * sizeof(gemma_piece_slot_t));
}

void gemma_worker_free(gemma_worker_t *w) {
    if (!w) return;
    free(w->pieces);
    free(w->symbols);
    free(w->queue);
    free(w->seg_syms);
    free(w);
}

#endif

#if GEMMA_UNIT_HOLDS(3)
/* ---- Exact Merge-Barrier Cut Fixpoint (CSR BFS over live MergeMap) ---- */

GEMMA_CROSS_UNIT uint64_t gemma_pow2_for_load75(uint64_t n) {
    uint64_t need = n + (n / 3u) + 16u;
    uint64_t cap = 16u;
    while (cap < need) {
        if (cap > (UINT64_MAX >> 1)) return 0;
        cap <<= 1;
    }
    return cap;
}

static int gemma_compute_barrier_bitsets(gemma_model_t *m, int64_t v_count) {
    uint64_t mcap = m->merge_mask + 1u;
    uint64_t n_live = 0;
    for (uint64_t h = 0; h < mcap; h++) {
        if (m->merges[h].key != UINT64_MAX) n_live++;
    }

    size_t bit_bytes = (size_t)((v_count + 7) / 8);
    uint8_t *ra_sp_bits = (uint8_t *)calloc(bit_bytes > 0 ? bit_bytes : 1u, 1);
    uint8_t *ra_nl_bits = (m->nl_id >= 0) ? (uint8_t *)calloc(bit_bytes > 0 ? bit_bytes : 1u, 1) : NULL;
    if (!ra_sp_bits || (m->nl_id >= 0 && !ra_nl_bits)) {
        free(ra_sp_bits); free(ra_nl_bits);
        return -1;
    }
    if (n_live == 0) {
        m->ra_sp = ra_sp_bits;
        m->ra_nl = ra_nl_bits;
        m->ra_bits = v_count;
        m->ra_sp_count = 0;
        m->ra_nl_count = 0;
        return 0;
    }

    uint32_t *left_off = (uint32_t *)calloc((size_t)v_count + 1u, sizeof(uint32_t));
    uint32_t *out_off  = (uint32_t *)calloc((size_t)v_count + 1u, sizeof(uint32_t));
    uint32_t *left_dst = (uint32_t *)malloc((size_t)n_live * sizeof(uint32_t));
    uint32_t *out_rhs  = (uint32_t *)malloc((size_t)n_live * sizeof(uint32_t));
    uint8_t  *lc       = (uint8_t  *)malloc((size_t)v_count);
    uint8_t  *ra       = (uint8_t  *)malloc((size_t)v_count);
    uint32_t *bfs_q    = (uint32_t *)malloc((size_t)v_count * sizeof(uint32_t));
    if (!left_off || !out_off || !left_dst || !out_rhs || !lc || !ra || !bfs_q) {
        free(ra_sp_bits); free(ra_nl_bits);
        free(left_off); free(out_off); free(left_dst); free(out_rhs);
        free(lc); free(ra); free(bfs_q);
        return -1;
    }

    /* Count degrees for CSR by_left (u -> w) and by_out (w -> right). */
    for (uint64_t h = 0; h < mcap; h++) {
        uint64_t k = m->merges[h].key;
        if (k == UINT64_MAX) continue;
        uint32_t l = (uint32_t)(k >> 32);
        uint32_t w = (uint32_t)m->merges[h].merged;
        left_off[l + 1u]++;
        out_off[w + 1u]++;
    }
    for (int64_t i = 0; i < v_count; i++) {
        left_off[i + 1] += left_off[i];
        out_off[i + 1]  += out_off[i];
    }
    uint32_t *left_cur = (uint32_t *)malloc((size_t)v_count * sizeof(uint32_t));
    uint32_t *out_cur  = (uint32_t *)malloc((size_t)v_count * sizeof(uint32_t));
    if (!left_cur || !out_cur) {
        free(ra_sp_bits); free(ra_nl_bits);
        free(left_off); free(out_off); free(left_dst); free(out_rhs);
        free(lc); free(ra); free(bfs_q); free(left_cur); free(out_cur);
        return -1;
    }
    memcpy(left_cur, left_off, (size_t)v_count * sizeof(uint32_t));
    memcpy(out_cur,  out_off,  (size_t)v_count * sizeof(uint32_t));

    for (uint64_t h = 0; h < mcap; h++) {
        uint64_t k = m->merges[h].key;
        if (k == UINT64_MAX) continue;
        uint32_t l = (uint32_t)(k >> 32);
        uint32_t r = (uint32_t)k;
        uint32_t w = (uint32_t)m->merges[h].merged;
        left_dst[left_cur[l]++] = w;
        out_rhs[out_cur[w]++]   = r;
    }
    free(left_cur);
    free(out_cur);

    int32_t targets[2] = {m->sp_id, m->nl_id};
    uint8_t *dst_bits[2] = {ra_sp_bits, ra_nl_bits};
    int64_t counts[2] = {0, 0};

    for (int ti = 0; ti < 2; ti++) {
        if (targets[ti] < 0 || !dst_bits[ti]) continue;
        memset(lc, 0, (size_t)v_count);
        memset(ra, 0, (size_t)v_count);

        /* Step 1: LC(target) via forward BFS along (u, *) -> w. */
        int64_t qh = 0, qt = 0;
        lc[targets[ti]] = 1;
        bfs_q[qt++] = (uint32_t)targets[ti];
        while (qh < qt) {
            uint32_t u = bfs_q[qh++];
            for (uint32_t e = left_off[u]; e < left_off[u + 1u]; e++) {
                uint32_t w = left_dst[e];
                if (!lc[w]) {
                    lc[w] = 1;
                    bfs_q[qt++] = w;
                }
            }
        }

        /* Step 2: DirectLeft = {L : exists R in LC, (L, R) in live_merges}. */
        qh = 0; qt = 0;
        for (uint64_t h = 0; h < mcap; h++) {
            uint64_t k = m->merges[h].key;
            if (k == UINT64_MAX) continue;
            uint32_t l = (uint32_t)(k >> 32);
            uint32_t r = (uint32_t)k;
            if (lc[r] && !ra[l]) {
                ra[l] = 1;
                bfs_q[qt++] = l;
            }
        }

        /* Step 3: RA = backward closure of DirectLeft along (*, v) -> w. */
        while (qh < qt) {
            uint32_t w = bfs_q[qh++];
            for (uint32_t e = out_off[w]; e < out_off[w + 1u]; e++) {
                uint32_t v = out_rhs[e];
                if (!ra[v]) {
                    ra[v] = 1;
                    bfs_q[qt++] = v;
                }
            }
        }

        int64_t cnt = 0;
        for (int64_t id = 0; id < v_count; id++) {
            if (ra[id]) {
                dst_bits[ti][(uint32_t)id >> 3] |= (uint8_t)(1u << ((uint32_t)id & 7u));
                cnt++;
            }
        }
        counts[ti] = cnt;
    }

    free(left_off); free(out_off); free(left_dst); free(out_rhs);
    free(lc); free(ra); free(bfs_q);

    m->ra_sp       = ra_sp_bits;
    m->ra_nl       = ra_nl_bits;
    m->ra_bits     = v_count;
    m->ra_sp_count = counts[0];
    m->ra_nl_count = counts[1];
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

/* ---- Model construction & parallel ASCII VocabSlot builder ---- */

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

    /* Build deduplicated MergeMap (last rank wins on duplicate pairs). */
    uint64_t mcap = gemma_pow2_for_load75((uint64_t)n_merges);
    if (mcap == 0) { gemma_model_free(m); return NULL; }
    m->merges = (gemma_merge_entry_t *)malloc(mcap * sizeof(gemma_merge_entry_t));
    if (!m->merges) { gemma_model_free(m); return NULL; }
    m->merge_mask = mcap - 1u;
    memset(m->merges, 0xff, mcap * sizeof(gemma_merge_entry_t));
    for (int64_t r = 0; r < n_merges; r++) {
        if (merge_left[r] < 0 || merge_right[r] < 0 || merge_out[r] < 0) {
            gemma_model_free(m);
            return NULL;
        }
        if (merge_left[r]  > max_id) max_id = merge_left[r];
        if (merge_right[r] > max_id) max_id = merge_right[r];
        if (merge_out[r]   > max_id) max_id = merge_out[r];
        uint64_t key = ((uint64_t)(uint32_t)merge_left[r] << 32) | (uint32_t)merge_right[r];
        uint64_t h = gemma_mix64(key) & m->merge_mask;
        while (m->merges[h].key != UINT64_MAX && m->merges[h].key != key) h = (h + 1u) & m->merge_mask;
        m->merges[h] = (gemma_merge_entry_t){key, (int32_t)r, merge_out[r]};
    }

    /* Compute exact merge-barrier bitsets RA(sp_id) and RA(nl_id). */
    if (max_id <= GEMMA_MAX_BARRIER_ID) {
        if (gemma_compute_barrier_bitsets(m, max_id + 1) != 0) {
            gemma_model_free(m);
            return NULL;
        }
        m->use_barrier_cuts = 1;
        for (int c = 0; c < 128; c++) {
            int32_t sym = m->ascii_init_id[c];
            m->ascii_can_precede_sp[c] = (uint8_t)gemma_ra_has(m->ra_sp, m->ra_bits, sym);
            m->ascii_can_precede_nl[c] = (m->nl_id >= 0) ? (uint8_t)gemma_ra_has(m->ra_nl, m->ra_bits, sym) : 1u;
        }
    } else {
        m->use_barrier_cuts = 0;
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

#endif

GEMMA_CROSS_UNIT int gemma_is_self_ascii_token(
    const gemma_model_t *m, gemma_worker_t *w, const uint8_t *p, int64_t n, int32_t want_id);
GEMMA_CROSS_UNIT uint64_t gemma_pow2_for_load75(uint64_t n);

#if GEMMA_UNIT_HOLDS(4)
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
    gemma_worker_t *w = gemma_worker_create();
    if (!w) {
        task->err = GEMMA_ERR_NOMEM;
        return NULL;
    }
    for (int64_t k = task->start; k < task->end; k++) {
        int64_t off = task->offsets[k];
        int64_t len = task->offsets[k + 1] - off;
        if (len < 2 || len > GEMMA_VOCAB_MAX_KEY_LEN) continue;
        int rc = gemma_is_self_ascii_token(task->m, w, task->tokens + off, len, task->ids[k]);
        if (rc < 0) {
            task->err = rc;
            break;
        }
        task->is_self[k] = (uint8_t)rc;
    }
    gemma_worker_free(w);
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

    uint64_t n_multi = 0, max_arena_bytes = 0;
    for (int64_t k = 0; k < n_tokens; k++) {
        int64_t len = offsets[k + 1] - offsets[k];
        if (len < 0) return GEMMA_ERR_ARGS;
        if (len >= 2 && len <= GEMMA_VOCAB_MAX_KEY_LEN) {
            n_multi++;
            if (len > GEMMA_L1_KEY_MAX) max_arena_bytes += (uint64_t)len;
        }
    }
    if (max_arena_bytes > (uint64_t)UINT32_MAX) return GEMMA_ERR_NOMEM;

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

    uint64_t vcap = gemma_pow2_for_load75(n_multi);
    if (vcap == 0) { free(is_self); return GEMMA_ERR_NOMEM; }
    gemma_vocab_slot_t *vtbl = (gemma_vocab_slot_t *)calloc(vcap, sizeof(gemma_vocab_slot_t));
    uint8_t *arena = (uint8_t *)malloc(max_arena_bytes > 0 ? (size_t)max_arena_bytes : 1u);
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
        if (len < 2 || len > GEMMA_VOCAB_MAX_KEY_LEN) continue;

        const uint8_t *p = ascii_tokens + off;
        uint32_t self_bit = is_self[k] ? GEMMA_VOCAB_META_IS_SELF : 0u;

        if (len <= GEMMA_L1_KEY_MAX) {
            uint64_t key = gemma_load_key8(p, len, tok_end);
            uint64_t h = gemma_hash_u64(key, (uint32_t)len);
            for (uint64_t slot = h & vmask;; slot = (slot + 1u) & vmask) {
                uint32_t meta = vtbl[slot].meta;
                if (meta == 0) {
                    vtbl[slot].u.inline_bytes = key;
                    vtbl[slot].id             = (uint32_t)ids[k];
                    vtbl[slot].meta           = (uint32_t)len | self_bit;
                    if (self_bit) n_self_stored++;
                    break;
                }
                if ((meta & GEMMA_VOCAB_LEN_MASK) == (uint32_t)len && vtbl[slot].u.inline_bytes == key) {
                    if (self_bit && !(meta & GEMMA_VOCAB_META_IS_SELF)) {
                        vtbl[slot].id   = (uint32_t)ids[k];
                        vtbl[slot].meta = (uint32_t)len | GEMMA_VOCAB_META_IS_SELF;
                        n_self_stored++;
                    }
                    break;
                }
            }
        } else {
            uint64_t h = gemma_hash_bytes_long(p, len);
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
                    vtbl[slot].meta            = (uint32_t)len | self_bit;
                    if (self_bit) n_self_stored++;
                    break;
                }
                if ((meta & GEMMA_VOCAB_LEN_MASK) == (uint32_t)len &&
                    vtbl[slot].u.ext.hash32 == h32 &&
                    memcmp(arena + vtbl[slot].u.ext.arena_off, p, (size_t)len) == 0) {
                    if (self_bit && !(meta & GEMMA_VOCAB_META_IS_SELF)) {
                        vtbl[slot].id   = (uint32_t)ids[k];
                        vtbl[slot].meta = (uint32_t)len | GEMMA_VOCAB_META_IS_SELF;
                        n_self_stored++;
                    }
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

#if GEMMA_UNIT_HOLDS(3)
void gemma_model_free(gemma_model_t *m) {
    if (!m) return;
    free(m->char_vocab);
    free(m->merges);
    free(m->ra_sp);
    free(m->ra_nl);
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
    m->use_barrier_cuts = (enable && m->ra_sp != NULL) ? 1 : 0;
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

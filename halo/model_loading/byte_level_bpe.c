/* byte_level_bpe.c — byte-level BPE with the Qwen2 pre-tokenizer over Unicode 16.0 character classes (C11).
 *
 * Exactness arguments are documented inline at every invariant:
 *   - 128 KiB L1 inline cache: 64-bit packed key + explicit 4-bit length disambiguates trailing NULs;
 *     bit-width guards (20/20/18 bits for tok0/tok1/tok2) prevent silent ID truncation.
 *   - 4 MiB 16-byte VocabSlot table: explicit is_self bit verified against exact BPE merge so
 *     ignore_merges = false never returns a non-self vocabulary entry; duplicate byte sequences
 *     keep any is_self=1 entry (at most one exists because BPE is deterministic).
 *   - Exact BPE merge: reproduces tokenizers::models::bpe::Word::merge_all (rank, pos) min-heap
 *     and stale-entry check (e->merged != top.merged), plus last-rank-wins on duplicate merges.
 *   - Unicode 16.0 lexer: strict RFC 3629 UTF-8 decoder + 2-stage Unicode 16.0 table (~39.25 KiB)
 *     with bit-7 NFC_UNSAFE (including NFD[0] starter-composition closure). Any NFC_UNSAFE or
 *     invalid UTF-8 byte rewinds the row and falls back whole to Rust/Python.
 *   - Qwen2 regex DFA: exact ordered-choice match of
 *     (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 *     including U+017F (long s) case fold in (?i:'s), matching Oniguruma 6.9.10.
 *   - Folded '<' added-token check: verified at load to hold only when all added tokens are plain
 *     ASCII starting with '<' (normalized=lstrip=rstrip=single_word=0); enforces LeftmostLongest
 *     and segment-boundary semantics at all 3 places '<' can be encountered (start, Alt 4, Alt 6).
 */
#define _POSIX_C_SOURCE 200809L

#include "byte_level_bpe.h"

#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
/* Avoid #include <immintrin.h>, which adds ~300 ms of header-parse latency to cold gcc builds.
 * GCC/Clang vector_size(32) + __builtin_ia32_pmovmskb256 emit the exact same AVX2 instructions
 * (vmovdqu, vpor, vpcmpeqb, vpmovmskb) inside target("avx2") with <2 ms compile cost. */
typedef char bpe_v32c __attribute__((vector_size(32)));
#define BPE_HAVE_X86_AVX2_TARGET 1
#else
#define BPE_HAVE_X86_AVX2_TARGET 0
#endif

/* ---- 128 KiB per-thread direct-mapped 16-byte inline multi-token cache ---- */
#define BPE_L1_CACHE_MASK  (BPE_L1_CACHE_SLOTS - 1u)
#define BPE_L1_KEY_MAX     8
#define BPE_L1_TOK_MAX     3

/* 64-bit payload bit layout:
 *   bits  0.. 3 (4 bits): key byte length (0 = empty slot; 1..8 valid)
 *   bits  4.. 5 (2 bits): ntok (1..3)
 *   bits  6..25 (20 bits): tok0 (0 .. 1,048,575)
 *   bits 26..45 (20 bits): tok1 (0 .. 1,048,575)
 *   bits 46..63 (18 bits): tok2 (0 .. 262,143)
 */
#define BPE_L1_LEN_MASK    0x0FULL
#define BPE_L1_NTOK_SHIFT  4
#define BPE_L1_NTOK_MASK   0x03ULL
#define BPE_L1_TOK0_SHIFT  6
#define BPE_L1_TOK1_SHIFT  26
#define BPE_L1_TOK2_SHIFT  46
#define BPE_L1_TOK20_MASK  0xFFFFFULL
#define BPE_L1_TOK18_MASK  0x3FFFFULL

typedef struct {
    uint64_t packed_key;
    uint64_t payload;
} bpe_l1_slot_t;

_Static_assert(sizeof(bpe_l1_slot_t) == 16, "bpe_l1_slot_t must be 16 bytes");
_Static_assert(sizeof(bpe_l1_slot_t) * BPE_L1_CACHE_SLOTS == 131072, "L1 cache must be 128 KiB");

/* ---- Shared 4 MiB 16-byte VocabSlot table with is_self bit ---- */
#define BPE_VOCAB_LEN_MASK      0xFFFFu
#define BPE_VOCAB_META_IS_SELF  (1u << 16)
#define BPE_VOCAB_MAX_KEY_LEN   65535

typedef struct {
    union {
        uint64_t inline_bytes; /* when len <= 8: zero-padded key bytes (zero arena chase, zero memcmp) */
        struct {
            uint32_t arena_off; /* when len > 8: byte offset into m->vocab_arena */
            uint32_t hash32;    /* upper 32 bits of 64-bit hash to reject misses without touching arena */
        } ext;
    } u;
    uint32_t id;   /* vocab token ID */
    uint32_t meta; /* bits 0..15: key byte len (0 = empty); bit 16: is_self (BPE(key) == [id]) */
} bpe_vocab_slot_t;

_Static_assert(sizeof(bpe_vocab_slot_t) == 16, "bpe_vocab_slot_t must be 16 bytes");

/* ---- Merge hash table & BPE Word::merge_all structures ---- */
#define BPE_STACK_MERGE_MAX 128
#define BPE_MAX_WORD_BYTES  (INT32_MAX / 4)

typedef struct {
    uint64_t key;    /* ((uint64_t)(uint32_t)left << 32) | (uint32_t)right; UINT64_MAX = empty */
    int32_t  rank;
    int32_t  merged;
} bpe_merge_entry_t;

_Static_assert(sizeof(bpe_merge_entry_t) == 16, "bpe_merge_entry_t must be 16 bytes");

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
    int32_t len; /* 0 = removed after merge */
} bpe_symbol_t;

typedef struct {
    int32_t rank;
    int32_t pos;
    int32_t merged;
} bpe_queued_merge_t;

/* ---- Added-token descriptor ---- */
typedef struct {
    int32_t offset;
    int32_t len;
    int32_t id;
    uint8_t flags;
} bpe_added_entry_t;

/* ---- Model (immutable after creation + build_vocab; shared read-only across threads) ---- */
struct bpe_model {
    uint8_t            ascii_class[128];
    uint8_t            nfc_mask; /* BPE_FLAG_NFC_UNSAFE when has_nfc != 0, else 0 */
    int32_t            use_avx2;
    int32_t            added_mode;

    uint8_t           *u16_stage1; /* BPE_U16_STAGE1_SIZE bytes */
    uint8_t           *u16_stage2; /* u16_n_blocks * 256 bytes */
    uint32_t           u16_n_blocks;

    int32_t            byte_ids[256];

    bpe_merge_entry_t *merges;
    uint64_t           merge_mask;

    bpe_vocab_slot_t  *vocab;
    uint64_t           vocab_mask;
    uint8_t           *vocab_arena;
    uint64_t           vocab_arena_size;

    /* Added-token state. */
    uint8_t           *added_bytes;
    bpe_added_entry_t *added_entries;       /* all added tokens, sorted by descending len */
    int32_t            n_added;
    int32_t            added_has_normalized;

    /* Fast path for BPE_ADDED_MODE_LT_INLINE (all added tokens are plain ASCII starting with '<'). */
    uint8_t            added_second[256];   /* 1 iff some added token has len >= 2 and content[1] == b */
    uint16_t           added_bkt_start[256];
    uint16_t           added_bkt_count[256];
    bpe_added_entry_t *added_by_second;     /* grouped by content[1], descending len within each bucket */
    int32_t            added_len1_id;       /* >= 0 if literal "<" is an added token, else -1 */
    uint8_t            added_len1_flags;

    /* Fallback detection tables for BPE_ADDED_MODE_FALLBACK. */
    uint8_t            added_first[256];
    int32_t            added_single_first;  /* >= 0 if all added tokens share one first byte, else -1 */
};

/* ---- Per-thread worker scratch (64-byte cache-line aligned to eliminate false sharing) ---- */
struct bpe_worker {
    bpe_l1_slot_t       cache[BPE_L1_CACHE_SLOTS]; /* 128 KiB direct-mapped L1 inline cache */
    bpe_symbol_t       *symbols;
    int64_t             symbols_cap;
    bpe_queued_merge_t *queue;
    int64_t             queue_cap;
};

/* ---- Direct output sink for a single row ---- */
typedef struct {
    int32_t *ids;
    int64_t  ids_cap;   /* <= INT32_MAX */
    int64_t  row_start;
    int64_t  write_pos;
    int64_t  uncut_len;
    int64_t  cap;
    int32_t  has_cap;
    int32_t  err;       /* BPE_OK, BPE_ERR_OVERFLOW, or BPE_ERR_NOMEM */
} bpe_row_sink_t;

/* Little-endian byte masks for zero-padding 1..8-byte keys. */
static const uint64_t BPE_LEN_MASK[9] = {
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

/* ---- Hashing & safe key loading ---- */

static inline uint64_t bpe_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* Hash for 1..8-byte zero-padded keys: mixes byte length so keys differing only in trailing NULs
 * distribute independently. Used identically by L1 cache and VocabSlot (len <= 8). */
static inline uint64_t bpe_hash_u64(uint64_t key, uint32_t len) {
    return bpe_mix64(key ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL));
}

/* Hash for keys with len > 8 bytes (VocabSlot extended probe only). */
static inline uint64_t bpe_hash_bytes_long(const uint8_t *p, int64_t n) {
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
    return bpe_mix64(h);
}

/* Safe little-endian load of n in [1..8] bytes without reading past buf_end. */
static inline uint64_t bpe_load_key8(const uint8_t *p, int64_t n, const uint8_t *buf_end) {
    uint64_t v = 0;
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    for (int64_t i = 0; i < n; i++) v |= (uint64_t)p[i] << (8 * i);
    (void)buf_end;
    return v;
#else
    if (__builtin_expect(p + 8 <= buf_end, 1)) {
        memcpy(&v, p, 8);
        return v & BPE_LEN_MASK[n];
    }
    memcpy(&v, p, (size_t)n);
    return v;
#endif
}

/* ---- Runtime-checked AVX2 ASCII + '<' pre-scan with bit-identical SWAR scalar twin ---- */

uint32_t bpe_scan_ascii_lt_scalar(const uint8_t *p, int64_t n) {
    uint64_t high_or = 0;
    uint64_t lt_or   = 0;
    const uint64_t lt_pat = 0x3C3C3C3C3C3C3C3CULL; /* '<' == 0x3C */
    const uint64_t lo_one = 0x0101010101010101ULL;
    const uint64_t hi_bit = 0x8080808080808080ULL;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        high_or |= v;
        /* Mycroft zero-byte detection: nonzero iff at least one byte of (v ^ lt_pat) is 0x00. */
        uint64_t x = v ^ lt_pat;
        lt_or |= (x - lo_one) & ~x & hi_bit;
    }
    uint32_t flags = 0;
    if ((high_or & hi_bit) != 0) flags |= BPE_SCAN_NON_ASCII;
    if (lt_or != 0)              flags |= BPE_SCAN_HAS_LT;
    for (; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u) flags |= BPE_SCAN_NON_ASCII;
        if (b == '<')   flags |= BPE_SCAN_HAS_LT;
    }
    return flags;
}

#if BPE_HAVE_X86_AVX2_TARGET
__attribute__((target("avx2")))
static uint32_t bpe_scan_ascii_lt_avx2(const uint8_t *p, int64_t n) {
    bpe_v32c high_or = {0};
    bpe_v32c lt_or   = {0};
    const bpe_v32c v_lt = {
        '<','<','<','<','<','<','<','<','<','<','<','<','<','<','<','<',
        '<','<','<','<','<','<','<','<','<','<','<','<','<','<','<','<'
    };
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        bpe_v32c v;
        memcpy(&v, p + i, 32);
        high_or |= v;
        lt_or   |= (bpe_v32c)(v == v_lt);
    }
    uint32_t flags = 0;
    if (__builtin_ia32_pmovmskb256(high_or) != 0) flags |= BPE_SCAN_NON_ASCII;
    if (__builtin_ia32_pmovmskb256(lt_or)   != 0) flags |= BPE_SCAN_HAS_LT;
    for (; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u) flags |= BPE_SCAN_NON_ASCII;
        if (b == '<')   flags |= BPE_SCAN_HAS_LT;
    }
    return flags;
}
#endif

uint32_t bpe_scan_ascii_lt_dispatch(const bpe_model_t *m, const uint8_t *p, int64_t n) {
#if BPE_HAVE_X86_AVX2_TARGET
    if (m && m->use_avx2 && n >= 32) return bpe_scan_ascii_lt_avx2(p, n);
#else
    (void)m;
#endif
    return bpe_scan_ascii_lt_scalar(p, n);
}

/* ---- Direct output sink helpers ---- */

static inline int bpe_sink_push1(bpe_row_sink_t *s, int32_t id) {
    int64_t u = s->uncut_len++;
    if (!s->has_cap || s->cap < 0 || u < s->cap) {
        if (__builtin_expect(s->write_pos >= s->ids_cap, 0)) {
            s->err = BPE_ERR_OVERFLOW;
            return -1;
        }
        s->ids[s->write_pos++] = id;
    }
    return 0;
}

static inline int bpe_sink_push_small(bpe_row_sink_t *s, const int32_t *toks, int32_t k) {
    if (__builtin_expect(!s->has_cap || s->cap < 0 || s->uncut_len + k <= s->cap, 1)) {
        if (__builtin_expect(s->write_pos + k > s->ids_cap, 0)) {
            s->err = BPE_ERR_OVERFLOW;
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
        if (bpe_sink_push1(s, toks[i]) != 0) return -1;
    }
    return 0;
}

/* ---- L1 inline multi-token cache pack helpers ---- */

static inline int bpe_l1_can_pack(int32_t ntok, const int32_t *toks) {
    /* Exactness guard: refuse caching if any token ID exceeds its inline bitfield width
     * (tok0: 20b, tok1: 20b, tok2: 18b) or is negative, preventing silent truncation. */
    if (ntok < 1 || ntok > BPE_L1_TOK_MAX) return 0;
    if ((uint32_t)toks[0] > BPE_L1_TOK20_MASK) return 0;
    if (ntok >= 2 && (uint32_t)toks[1] > BPE_L1_TOK20_MASK) return 0;
    if (ntok == 3 && (uint32_t)toks[2] > BPE_L1_TOK18_MASK) return 0;
    return 1;
}

static inline uint64_t bpe_l1_pack(uint32_t len, int32_t ntok, const int32_t *toks) {
    uint64_t p = (uint64_t)len | ((uint64_t)(uint32_t)ntok << BPE_L1_NTOK_SHIFT);
    p |= ((uint64_t)(uint32_t)toks[0]) << BPE_L1_TOK0_SHIFT;
    if (ntok >= 2) p |= ((uint64_t)(uint32_t)toks[1]) << BPE_L1_TOK1_SHIFT;
    if (ntok == 3) p |= ((uint64_t)(uint32_t)toks[2]) << BPE_L1_TOK2_SHIFT;
    return p;
}

/* ---- Exact BPE merge (reproduces tokenizers Word::merge_all) ---- */

static inline const bpe_merge_entry_t *bpe_find_merge(const bpe_model_t *m, int32_t left, int32_t right) {
    uint64_t key = ((uint64_t)(uint32_t)left << 32) | (uint32_t)right;
    uint64_t mask = m->merge_mask;
    const bpe_merge_entry_t *tbl = m->merges;
    for (uint64_t h = bpe_mix64(key) & mask;; h = (h + 1) & mask) {
        uint64_t k = tbl[h].key;
        if (k == key) return &tbl[h];
        if (k == UINT64_MAX) return NULL;
    }
}

static inline int bpe_merge_before(bpe_queued_merge_t a, bpe_queued_merge_t b) {
    return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos);
}

static inline void bpe_heap_push(bpe_queued_merge_t *q, int64_t *qn, bpe_queued_merge_t x) {
    int64_t i = (*qn)++;
    while (i > 0) {
        int64_t parent = (i - 1) >> 1;
        if (!bpe_merge_before(x, q[parent])) break;
        q[i] = q[parent];
        i = parent;
    }
    q[i] = x;
}

static inline bpe_queued_merge_t bpe_heap_pop(bpe_queued_merge_t *q, int64_t *qn) {
    bpe_queued_merge_t top = q[0];
    bpe_queued_merge_t last = q[--(*qn)];
    int64_t n = *qn;
    int64_t i = 0;
    for (;;) {
        int64_t child = (i << 1) + 1;
        if (child >= n) break;
        if (child + 1 < n && bpe_merge_before(q[child + 1], q[child])) child++;
        if (!bpe_merge_before(q[child], last)) break;
        q[i] = q[child];
        i = child;
    }
    q[i] = last;
    return top;
}

static inline void bpe_try_push_merge(
    const bpe_model_t *m, bpe_queued_merge_t *q, int64_t *qn,
    int32_t pos, int32_t left, int32_t right
) {
    const bpe_merge_entry_t *e = bpe_find_merge(m, left, right);
    if (e) bpe_heap_push(q, qn, (bpe_queued_merge_t){e->rank, pos, e->merged});
}

static int bpe_worker_ensure_merge_scratch(bpe_worker_t *w, int64_t n) {
    if (n > w->symbols_cap) {
        int64_t cap = w->symbols_cap ? w->symbols_cap : 256;
        while (cap < n) cap *= 2;
        bpe_symbol_t *s = (bpe_symbol_t *)realloc(w->symbols, (size_t)cap * sizeof(bpe_symbol_t));
        if (!s) return BPE_ERR_NOMEM;
        w->symbols = s;
        w->symbols_cap = cap;
    }
    /* Upper bound on heap insertions: (n - 1) initial pairs + at most 2 per merge * (n - 1) merges = 3n - 3. */
    int64_t q_need = 3 * n;
    if (q_need > w->queue_cap) {
        int64_t cap = w->queue_cap ? w->queue_cap : 1024;
        while (cap < q_need) cap *= 2;
        bpe_queued_merge_t *q = (bpe_queued_merge_t *)realloc(w->queue, (size_t)cap * sizeof(bpe_queued_merge_t));
        if (!q) return BPE_ERR_NOMEM;
        w->queue = q;
        w->queue_cap = cap;
    }
    return BPE_OK;
}

/* Exact Word::merge_all into caller sink; also captures up to BPE_L1_TOK_MAX output ids into
 * cap_toks[0..*cap_ntok-1] (setting *cap_ntok = BPE_L1_TOK_MAX + 1 if more than 3 tokens).
 * Returns 0 on success, -1 on sink/nomem error (sets sink->err). */
static int bpe_merge_word_core(
    const bpe_model_t *m,
    bpe_worker_t      *w,
    bpe_row_sink_t    *sink,
    const uint8_t     *p,
    int64_t            n,
    int32_t            cap_toks[BPE_L1_TOK_MAX],
    int32_t           *cap_ntok
) {
    /* Exact fast path for n == 2: at most one pair (b0, b1). */
    if (n == 2) {
        int32_t a = m->byte_ids[p[0]];
        int32_t b = m->byte_ids[p[1]];
        const bpe_merge_entry_t *e = bpe_find_merge(m, a, b);
        if (e) {
            cap_toks[0] = e->merged;
            *cap_ntok = 1;
            return bpe_sink_push1(sink, e->merged);
        }
        cap_toks[0] = a;
        cap_toks[1] = b;
        *cap_ntok = 2;
        return bpe_sink_push_small(sink, cap_toks, 2);
    }

    /* Exact fast path for n == 3: provably identical to Word::merge_all even under duplicate
     * merged IDs (pos 0 wins rank ties over pos 1; stale pair at pos 0 either has same merged id
     * as the newly formed (s0, m12) or is discarded by the stale-entry check). */
    if (n == 3) {
        int32_t a = m->byte_ids[p[0]];
        int32_t b = m->byte_ids[p[1]];
        int32_t c = m->byte_ids[p[2]];
        const bpe_merge_entry_t *e0 = bpe_find_merge(m, a, b);
        const bpe_merge_entry_t *e1 = bpe_find_merge(m, b, c);
        if (!e0 && !e1) {
            cap_toks[0] = a; cap_toks[1] = b; cap_toks[2] = c;
            *cap_ntok = 3;
            return bpe_sink_push_small(sink, cap_toks, 3);
        }
        if (e0 && (!e1 || e0->rank <= e1->rank)) {
            const bpe_merge_entry_t *e2 = bpe_find_merge(m, e0->merged, c);
            if (e2) {
                cap_toks[0] = e2->merged;
                *cap_ntok = 1;
                return bpe_sink_push1(sink, e2->merged);
            }
            cap_toks[0] = e0->merged; cap_toks[1] = c;
            *cap_ntok = 2;
            return bpe_sink_push_small(sink, cap_toks, 2);
        } else {
            const bpe_merge_entry_t *e2 = bpe_find_merge(m, a, e1->merged);
            if (e2) {
                cap_toks[0] = e2->merged;
                *cap_ntok = 1;
                return bpe_sink_push1(sink, e2->merged);
            }
            cap_toks[0] = a; cap_toks[1] = e1->merged;
            *cap_ntok = 2;
            return bpe_sink_push_small(sink, cap_toks, 2);
        }
    }

    bpe_symbol_t       sym_stack[BPE_STACK_MERGE_MAX];
    bpe_queued_merge_t q_stack[3 * BPE_STACK_MERGE_MAX];
    bpe_symbol_t       *s;
    bpe_queued_merge_t *q;

    if (n <= BPE_STACK_MERGE_MAX) {
        s = sym_stack;
        q = q_stack;
    } else {
        if (bpe_worker_ensure_merge_scratch(w, n) != BPE_OK) {
            sink->err = BPE_ERR_NOMEM;
            return -1;
        }
        s = w->symbols;
        q = w->queue;
    }

    for (int64_t i = 0; i < n; i++) {
        s[i].id   = m->byte_ids[p[i]];
        s[i].prev = (int32_t)(i - 1);
        s[i].next = (i + 1 < n) ? (int32_t)(i + 1) : -1;
        s[i].len  = 1;
    }

    int64_t qn = 0;
    for (int64_t i = 0; i + 1 < n; i++) {
        bpe_try_push_merge(m, q, &qn, (int32_t)i, s[i].id, s[i + 1].id);
    }

    while (qn > 0) {
        bpe_queued_merge_t top = bpe_heap_pop(q, &qn);
        bpe_symbol_t *cur = &s[top.pos];
        if (cur->len == 0 || cur->next == -1) continue;
        bpe_symbol_t *right = &s[cur->next];
        /* Exact tokenizers Word::merge_all stale-entry rule (word.rs:200-206). */
        const bpe_merge_entry_t *e = bpe_find_merge(m, cur->id, right->id);
        if (!e || e->merged != top.merged) continue;

        cur->id   = top.merged;
        cur->len += right->len;
        cur->next = right->next;
        right->len = 0;
        if (cur->next != -1) s[cur->next].prev = top.pos;
        if (cur->prev != -1) bpe_try_push_merge(m, q, &qn, cur->prev, s[cur->prev].id, cur->id);
        if (cur->next != -1) bpe_try_push_merge(m, q, &qn, top.pos, cur->id, s[cur->next].id);
    }

    int32_t ntok = 0;
    for (int32_t idx = 0; idx != -1; idx = s[idx].next) {
        int32_t id = s[idx].id;
        if (ntok < BPE_L1_TOK_MAX) cap_toks[ntok] = id;
        if (ntok <= BPE_L1_TOK_MAX) ntok++;
        if (bpe_sink_push1(sink, id) != 0) return -1;
    }
    *cap_ntok = ntok;
    return 0;
}

/* Self-token verification helper for bpe_model_build_vocab: returns 1 iff BPE(p[0..n)) == [want_id],
 * 0 if not, or BPE_ERR_NOMEM on OOM. */
static int bpe_is_self_token(
    const bpe_model_t *m, bpe_worker_t *w, const uint8_t *p, int64_t n, int32_t want_id
) {
    int32_t out_buf[2];
    bpe_row_sink_t sink = {
        .ids = out_buf,
        .ids_cap = 2,
        .row_start = 0,
        .write_pos = 0,
        .uncut_len = 0,
        .cap = 2,
        .has_cap = 1,
        .err = BPE_OK,
    };
    int32_t cap_toks[BPE_L1_TOK_MAX];
    int32_t cap_ntok = 0;
    int rc = bpe_merge_word_core(m, w, &sink, p, n, cap_toks, &cap_ntok);
    if (rc != 0) return sink.err;
    return (sink.uncut_len == 1 && out_buf[0] == want_id) ? 1 : 0;
}

/* ---- 3-tier emit_word hot path: 128 KiB L1 inline cache -> 4 MiB VocabSlot -> exact BPE ---- */

static inline int bpe_emit_word(
    const bpe_model_t *m,
    bpe_worker_t      *w,
    bpe_row_sink_t    *sink,
    const uint8_t     *p,
    int64_t            n,
    const uint8_t     *row_end
) {
    if (__builtin_expect(n == 1, 0)) {
        return bpe_sink_push1(sink, m->byte_ids[p[0]]);
    }

    if (__builtin_expect(n <= BPE_L1_KEY_MAX, 1)) {
        uint64_t key = bpe_load_key8(p, n, row_end);
        uint64_t h   = bpe_hash_u64(key, (uint32_t)n);

        /* Tier 1: 128 KiB per-thread direct-mapped 16-byte inline multi-token cache (1 load, 0 memcmp). */
        bpe_l1_slot_t *l1 = &w->cache[h & BPE_L1_CACHE_MASK];
        uint64_t payload = l1->payload;
        if (__builtin_expect(l1->packed_key == key && (payload & BPE_L1_LEN_MASK) == (uint64_t)n, 1)) {
            int32_t ntok = (int32_t)((payload >> BPE_L1_NTOK_SHIFT) & BPE_L1_NTOK_MASK);
            int32_t toks[3];
            toks[0] = (int32_t)((payload >> BPE_L1_TOK0_SHIFT) & BPE_L1_TOK20_MASK);
            if (ntok >= 2) toks[1] = (int32_t)((payload >> BPE_L1_TOK1_SHIFT) & BPE_L1_TOK20_MASK);
            if (ntok == 3) toks[2] = (int32_t)(payload >> BPE_L1_TOK2_SHIFT);
            return bpe_sink_push_small(sink, toks, ntok);
        }

        /* Tier 2: shared 4 MiB 16-byte VocabSlot table with is_self bit (reuses hash h, 0 memcmp). */
        if (__builtin_expect(m->vocab != NULL, 1)) {
            uint64_t vmask = m->vocab_mask;
            const bpe_vocab_slot_t *vtbl = m->vocab;
            for (uint64_t k = h & vmask;; k = (k + 1) & vmask) {
                uint32_t meta = vtbl[k].meta;
                if (meta == 0) break;
                if ((meta & BPE_VOCAB_LEN_MASK) == (uint32_t)n && vtbl[k].u.inline_bytes == key) {
                    if (meta & BPE_VOCAB_META_IS_SELF) {
                        int32_t id = (int32_t)vtbl[k].id;
                        if (bpe_l1_can_pack(1, &id)) {
                            l1->packed_key = key;
                            l1->payload    = bpe_l1_pack((uint32_t)n, 1, &id);
                        }
                        return bpe_sink_push1(sink, id);
                    }
                    /* Key exists in vocab with is_self == 0: cannot be a self-token, stop probing. */
                    break;
                }
            }
        }

        /* Tier 3: exact BPE merge + populate 128 KiB L1 inline cache when 1..3 tokens fit. */
        int32_t cap_toks[BPE_L1_TOK_MAX];
        int32_t cap_ntok = 0;
        if (bpe_merge_word_core(m, w, sink, p, n, cap_toks, &cap_ntok) != 0) return -1;
        if (bpe_l1_can_pack(cap_ntok, cap_toks)) {
            l1->packed_key = key;
            l1->payload    = bpe_l1_pack((uint32_t)n, cap_ntok, cap_toks);
        }
        return 0;
    }

    /* Long word (n > 8): skip 128 KiB L1 cache; probe 4 MiB VocabSlot via hash32 + vocab_arena. */
    if (n <= BPE_VOCAB_MAX_KEY_LEN && m->vocab != NULL) {
        uint64_t h = bpe_hash_bytes_long(p, n);
        uint32_t h32 = (uint32_t)(h >> 32);
        uint64_t vmask = m->vocab_mask;
        const bpe_vocab_slot_t *vtbl = m->vocab;
        for (uint64_t k = h & vmask;; k = (k + 1) & vmask) {
            uint32_t meta = vtbl[k].meta;
            if (meta == 0) break;
            if ((meta & BPE_VOCAB_LEN_MASK) == (uint32_t)n && vtbl[k].u.ext.hash32 == h32 &&
                memcmp(m->vocab_arena + vtbl[k].u.ext.arena_off, p, (size_t)n) == 0) {
                if (meta & BPE_VOCAB_META_IS_SELF) {
                    return bpe_sink_push1(sink, (int32_t)vtbl[k].id);
                }
                break;
            }
        }
    }

    int32_t cap_toks[BPE_L1_TOK_MAX];
    int32_t cap_ntok = 0;
    return bpe_merge_word_core(m, w, sink, p, n, cap_toks, &cap_ntok);
}

/* ---- Strict RFC 3629 UTF-8 decoder + 2-stage Unicode 16.0 lookup ---- */

static inline uint8_t bpe_decode_utf8_cls(
    const bpe_model_t *m, const uint8_t *t, int64_t pos, int64_t n,
    int64_t *step_out, uint8_t *cls_out
) {
    uint8_t b0 = t[pos];
    if (__builtin_expect(b0 < 0x80u, 1)) {
        *step_out = 1;
        *cls_out = m->ascii_class[b0];
        return BPE_FB_NONE;
    }

    uint32_t cp;
    int64_t len;
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (__builtin_expect(pos + 2 > n, 0)) return BPE_FB_INVALID_UTF8;
        uint8_t b1 = t[pos + 1];
        if (__builtin_expect((b1 & 0xC0u) != 0x80u, 0)) return BPE_FB_INVALID_UTF8;
        cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        len = 2;
    } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (__builtin_expect(pos + 3 > n, 0)) return BPE_FB_INVALID_UTF8;
        uint8_t b1 = t[pos + 1];
        uint8_t b2 = t[pos + 2];
        if (__builtin_expect((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u, 0)) {
            return BPE_FB_INVALID_UTF8;
        }
        /* Reject overlong (< U+0800) and UTF-16 surrogates (U+D800..U+DFFF). */
        if (__builtin_expect((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u), 0)) {
            return BPE_FB_INVALID_UTF8;
        }
        cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        len = 3;
    } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (__builtin_expect(pos + 4 > n, 0)) return BPE_FB_INVALID_UTF8;
        uint8_t b1 = t[pos + 1];
        uint8_t b2 = t[pos + 2];
        uint8_t b3 = t[pos + 3];
        if (__builtin_expect((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u, 0)) {
            return BPE_FB_INVALID_UTF8;
        }
        /* Reject overlong (< U+10000) and code points > U+10FFFF. */
        if (__builtin_expect((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u), 0)) {
            return BPE_FB_INVALID_UTF8;
        }
        cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
             ((uint32_t)(b2 & 0x3Fu) << 6)  | (uint32_t)(b3 & 0x3Fu);
        len = 4;
    } else {
        /* Reject 0x80..0xC1 (stray continuation / overlong 2-byte) and 0xF5..0xFF. */
        return BPE_FB_INVALID_UTF8;
    }

    /* cp is guaranteed in [0x0080, 0xD7FF] U [0xE000, 0x10FFFF]; (cp >> 8) < 4352. */
    uint8_t entry = m->u16_stage2[((uint32_t)m->u16_stage1[cp >> BPE_U16_BLOCK_SHIFT] << BPE_U16_BLOCK_SHIFT) |
                                  (cp & (BPE_U16_BLOCK_SIZE - 1u))];
    if (__builtin_expect((entry & m->nfc_mask) != 0, 0)) return BPE_FB_NFC_UNSAFE;
    *step_out = len;
    *cls_out = entry & BPE_CLS_MASK;
    return BPE_FB_NONE;
}

/* ---- Added-token matching helpers ---- */

/* Match longest added token at p (where p[0] == '<') under BPE_ADDED_MODE_LT_INLINE.
 * Each second-byte bucket is sorted by descending length, so the first match is LeftmostLongest.
 * Returns matched byte length (> 0) or 0 if no added token matches. */
static inline int64_t bpe_match_added_lt(
    const bpe_model_t *m, const uint8_t *p, int64_t rem, int32_t *out_id
) {
    if (rem >= 2 && m->added_second[p[1]]) {
        uint16_t start = m->added_bkt_start[p[1]];
        uint16_t count = m->added_bkt_count[p[1]];
        const bpe_added_entry_t *e = m->added_by_second + start;
        const uint8_t *ab = m->added_bytes;
        for (uint16_t k = 0; k < count; k++) {
            int32_t alen = e[k].len;
            if (alen <= rem && memcmp(p + 2, ab + e[k].offset + 2, (size_t)(alen - 2)) == 0) {
                *out_id = e[k].id;
                return (int64_t)alen;
            }
        }
    }
    if (__builtin_expect(m->added_len1_id >= 0, 0)) {
        *out_id = m->added_len1_id;
        return 1;
    }
    return 0;
}

/* General fallback scanner when tokenizer breaks the '<'/plain-ASCII added-token assumption. */
static int bpe_holds_fallback_added(const bpe_model_t *m, const uint8_t *t, int64_t n) {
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

/* ---- Qwen2 pre-tokenizer lexers ---- */

/* Fast pure-ASCII path (no byte >= 0x80 and no '<' anywhere in row):
 * Zero UTF-8 decoding, zero Unicode table lookups, zero NFC_UNSAFE checks, zero added-token checks.
 * Returns 0 on success, 1 on fallback (word too long), -1 on sink/nomem error. */
static int bpe_lex_ascii_plain(
    const bpe_model_t *m,
    bpe_worker_t      *w,
    bpe_row_sink_t    *sink,
    const uint8_t     *t,
    int64_t            n,
    uint8_t           *fb_reason
) {
    const uint8_t *ac = m->ascii_class;
    const uint8_t *row_end = t + n;

    for (int64_t i = 0; i < n;) {
        uint8_t c = t[i];
        uint8_t k = ac[c];
        int64_t j;

        /* Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) — ASCII only (U+017F absent in pure-ASCII row). */
        if (c == '\'' && i + 1 < n) {
            uint8_t d1 = t[i + 1] | 0x20u;
            if (d1 == 's' || d1 == 't' || d1 == 'm' || d1 == 'd') {
                j = i + 2;
                goto emit;
            }
            if (i + 2 < n) {
                uint8_t d2 = t[i + 2] | 0x20u;
                if ((d1 == 'r' && d2 == 'e') || (d1 == 'v' && d2 == 'e') || (d1 == 'l' && d2 == 'l')) {
                    j = i + 3;
                    goto emit;
                }
            }
        }

        /* Alt 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
        if (k == BPE_CLS_LETTER) {
            j = i + 1;
            while (j < n && ac[t[j]] == BPE_CLS_LETTER) j++;
        } else if ((k == BPE_CLS_SPACE || k == BPE_CLS_OTHER) && i + 1 < n && ac[t[i + 1]] == BPE_CLS_LETTER) {
            j = i + 2;
            while (j < n && ac[t[j]] == BPE_CLS_LETTER) j++;
        }
        /* Alt 3: \p{N} */
        else if (k == BPE_CLS_NUMBER) {
            j = i + 1;
        }
        /* Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]* */
        else if (k == BPE_CLS_OTHER || (c == ' ' && i + 1 < n && ac[t[i + 1]] == BPE_CLS_OTHER)) {
            j = (k == BPE_CLS_OTHER) ? i + 1 : i + 2;
            while (j < n && ac[t[j]] == BPE_CLS_OTHER) j++;
            while (j < n && ac[t[j]] == BPE_CLS_NEWLINE) j++;
        }
        /* Alt 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ */
        else {
            int64_t last_nl_end = -1;
            j = i;
            while (j < n) {
                uint8_t kj = ac[t[j]];
                if (kj == BPE_CLS_NEWLINE) {
                    j++;
                    last_nl_end = j;
                } else if (kj == BPE_CLS_SPACE) {
                    j++;
                } else {
                    break;
                }
            }
            if (last_nl_end != -1) {
                j = last_nl_end;
            } else if (j < n && j - 1 > i) {
                j = j - 1;
            }
        }

    emit:
        if (__builtin_expect(j - i > BPE_MAX_WORD_BYTES, 0)) {
            *fb_reason = BPE_FB_WORD_TOO_LONG;
            return 1;
        }
        if (bpe_emit_word(m, w, sink, t + i, j - i, row_end) != 0) return -1;
        i = j;
    }
    return 0;
}

/* Full Unicode 16.0 Qwen2 lexer + folded '<' added-token matcher + strict RFC 3629 UTF-8 +
 * whole-row NFC_UNSAFE check.
 *
 * Exactness of folded '<' added tokens (when check_lt != 0):
 *   Because AddedVocabulary splits BEFORE the pre-tokenizer regex, any matching added token at
 *   byte offset p acts as a hard segment boundary ending the text before p. In the Qwen2 regex,
 *   '<' (CLS_OTHER) can only be reached without being at token start `i` in three places:
 *     - Immediately after a single CLS_SPACE or CLS_OTHER char (Place 2a: " <|im_end|>", "!<|im_end|>")
 *     - Inside Alt 4's CLS_OTHER+ run (Place 2b: "!!<|im_end|>", " <<|im_end|>")
 *     - Immediately after Alt 6's \s+ run (Place 3: "   <|im_end|>", suppressing 1-char backtrack)
 *   Checking all 3 plus Place 1 (t[i] == '<') reproduces AddedVocabulary(LeftmostLongest) + Split
 *   identically on every input string.
 *
 * Returns 0 on success, 1 on whole-row fallback (*fb_reason set), -1 on sink/nomem error. */
static int bpe_lex_unicode(
    const bpe_model_t       *m,
    bpe_worker_t            *w,
    bpe_row_sink_t          *sink,
    const uint8_t           *t,
    int64_t                  n,
    const bpe_encode_opts_t *opts,
    int                      check_lt,
    uint8_t                 *fb_reason
) {
    const uint8_t *row_end = t + n;

    for (int64_t i = 0; i < n;) {
        int64_t word_end = i;
        int64_t next_i = i;
        int32_t trailing_added_id = -1;

        /* Place 1: added token starting at current position t[i] == '<' (checked before Alt 2 & Alt 4). */
        if (__builtin_expect(check_lt && t[i] == '<', 0)) {
            int32_t added_id = 0;
            int64_t mlen = bpe_match_added_lt(m, t + i, n - i, &added_id);
            if (mlen > 0) {
                if (__builtin_expect(opts->encode_special_tokens != 0, 0)) {
                    *fb_reason = BPE_FB_ADDED_TOKEN;
                    return 1;
                }
                if (bpe_sink_push1(sink, added_id) != 0) return -1;
                i += mlen;
                continue;
            }
        }

        int64_t step0 = 0;
        uint8_t k0 = 0;
        uint8_t err = bpe_decode_utf8_cls(m, t, i, n, &step0, &k0);
        if (__builtin_expect(err != BPE_FB_NONE, 0)) {
            *fb_reason = err;
            return 1;
        }

        /* Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) including Unicode U+017F ('ſ' -> 's'). */
        if (t[i] == '\'' && i + 1 < n) {
            int64_t clen = 0;
            uint8_t d1 = t[i + 1] | 0x20u;
            if (d1 == 's' || d1 == 't' || d1 == 'm' || d1 == 'd') {
                clen = 2;
            } else if (i + 2 < n) {
                uint8_t d2 = t[i + 2] | 0x20u;
                if ((d1 == 'r' && d2 == 'e') || (d1 == 'v' && d2 == 'e') || (d1 == 'l' && d2 == 'l')) {
                    clen = 3;
                } else if (t[i + 1] == 0xC5u && t[i + 2] == 0xBFu) {
                    /* U+017F (LATIN SMALL LETTER LONG S): only non-ASCII code point in Unicode 16.0
                     * that case-folds to any contraction suffix in Oniguruma 6.9.10; NFC-safe. */
                    clen = 3;
                }
            }
            if (clen > 0) {
                word_end = next_i = i + clen;
                goto emit_uni;
            }
        }

        /* Alt 3: \p{N} (single Unicode number code point). */
        if (k0 == BPE_CLS_NUMBER) {
            word_end = next_i = i + step0;
            goto emit_uni;
        }

        /* Alt 2a: \p{L}+ starting directly with a letter. */
        if (k0 == BPE_CLS_LETTER) {
            int64_t j = i + step0;
            while (j < n) {
                int64_t step = 0;
                uint8_t kj = 0;
                err = bpe_decode_utf8_cls(m, t, j, n, &step, &kj);
                if (__builtin_expect(err != BPE_FB_NONE, 0)) {
                    *fb_reason = err;
                    return 1;
                }
                if (kj != BPE_CLS_LETTER) break;
                j += step;
            }
            word_end = next_i = j;
            goto emit_uni;
        }

        /* Now k0 is BPE_CLS_SPACE, BPE_CLS_OTHER, or BPE_CLS_NEWLINE.
         * For SPACE or OTHER, peek at i + step0 (checking Place 2a added token first). */
        if (k0 == BPE_CLS_SPACE || k0 == BPE_CLS_OTHER) {
            int64_t p1 = i + step0;
            if (p1 < n) {
                /* Place 2a: added token immediately after single SPACE or OTHER char
                 * (e.g. " <|im_end|>", "\t<|im_end|>", "\u00A0<|im_end|>", "!<|im_end|>"). */
                if (__builtin_expect(check_lt && t[p1] == '<', 0)) {
                    int32_t added_id = 0;
                    int64_t mlen = bpe_match_added_lt(m, t + p1, n - p1, &added_id);
                    if (mlen > 0) {
                        if (__builtin_expect(opts->encode_special_tokens != 0, 0)) {
                            *fb_reason = BPE_FB_ADDED_TOKEN;
                            return 1;
                        }
                        word_end = p1;
                        trailing_added_id = added_id;
                        next_i = p1 + mlen;
                        goto emit_uni;
                    }
                }

                int64_t step1 = 0;
                uint8_t k1 = 0;
                err = bpe_decode_utf8_cls(m, t, p1, n, &step1, &k1);
                if (__builtin_expect(err != BPE_FB_NONE, 0)) {
                    *fb_reason = err;
                    return 1;
                }

                /* Alt 2b: [^\r\n\p{L}\p{N}]\p{L}+ */
                if (k1 == BPE_CLS_LETTER) {
                    int64_t j = p1 + step1;
                    while (j < n) {
                        int64_t step = 0;
                        uint8_t kj = 0;
                        err = bpe_decode_utf8_cls(m, t, j, n, &step, &kj);
                        if (__builtin_expect(err != BPE_FB_NONE, 0)) {
                            *fb_reason = err;
                            return 1;
                        }
                        if (kj != BPE_CLS_LETTER) break;
                        j += step;
                    }
                    word_end = next_i = j;
                    goto emit_uni;
                }

                /* Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]* (note: optional prefix is literal ASCII ' ' only). */
                if (k0 == BPE_CLS_OTHER || (t[i] == ' ' && k1 == BPE_CLS_OTHER)) {
                    int64_t j = (k1 == BPE_CLS_OTHER) ? (p1 + step1) : p1;
                    int64_t pending_added_len = 0;

                    while (j < n) {
                        /* Place 2b: added token inside CLS_OTHER+ run (stops before [\r\n]*). */
                        if (__builtin_expect(check_lt && t[j] == '<', 0)) {
                            int32_t added_id = 0;
                            int64_t mlen = bpe_match_added_lt(m, t + j, n - j, &added_id);
                            if (mlen > 0) {
                                if (__builtin_expect(opts->encode_special_tokens != 0, 0)) {
                                    *fb_reason = BPE_FB_ADDED_TOKEN;
                                    return 1;
                                }
                                trailing_added_id = added_id;
                                pending_added_len = mlen;
                                break;
                            }
                        }
                        int64_t step = 0;
                        uint8_t kj = 0;
                        err = bpe_decode_utf8_cls(m, t, j, n, &step, &kj);
                        if (__builtin_expect(err != BPE_FB_NONE, 0)) {
                            *fb_reason = err;
                            return 1;
                        }
                        if (kj != BPE_CLS_OTHER) break;
                        j += step;
                    }
                    if (pending_added_len == 0) {
                        while (j < n && (t[j] == '\r' || t[j] == '\n')) j++;
                    }
                    word_end = j;
                    next_i = j + pending_added_len;
                    goto emit_uni;
                }
            } else if (k0 == BPE_CLS_OTHER) {
                /* Single trailing CLS_OTHER char at end of row (Alt 4). */
                word_end = next_i = p1;
                goto emit_uni;
            }
        }

        /* Alt 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
         * Reached only when k0 is BPE_CLS_SPACE or BPE_CLS_NEWLINE. */
        {
            int64_t last_nl_end = (k0 == BPE_CLS_NEWLINE) ? (i + step0) : -1;
            int64_t last_char_start = i;
            int64_t j = i + step0;
            int32_t ws_added_id = -1;
            int64_t ws_added_len = 0;

            while (j < n) {
                /* Place 3: added token immediately after \s run -> hard segment boundary!
                 * Prevents Alt 6 from backtracking by 1 char when last_nl_end == -1. */
                if (__builtin_expect(check_lt && t[j] == '<', 0)) {
                    int32_t added_id = 0;
                    int64_t mlen = bpe_match_added_lt(m, t + j, n - j, &added_id);
                    if (mlen > 0) {
                        if (__builtin_expect(opts->encode_special_tokens != 0, 0)) {
                            *fb_reason = BPE_FB_ADDED_TOKEN;
                            return 1;
                        }
                        ws_added_id = added_id;
                        ws_added_len = mlen;
                        break;
                    }
                }
                int64_t step = 0;
                uint8_t kj = 0;
                err = bpe_decode_utf8_cls(m, t, j, n, &step, &kj);
                if (__builtin_expect(err != BPE_FB_NONE, 0)) {
                    *fb_reason = err;
                    return 1;
                }
                if (kj == BPE_CLS_NEWLINE) {
                    last_char_start = j;
                    j += step;
                    last_nl_end = j;
                } else if (kj == BPE_CLS_SPACE) {
                    last_char_start = j;
                    j += step;
                } else {
                    break;
                }
            }

            if (last_nl_end != -1) {
                /* Alt 5: \s*[\r\n]+ stops at last_nl_end (strictly <= j, never crosses added token). */
                word_end = next_i = last_nl_end;
            } else if (ws_added_len > 0) {
                /* Alt 6 at hard segment boundary before added token: emit entire \s run + added token. */
                word_end = j;
                trailing_added_id = ws_added_id;
                next_i = j + ws_added_len;
            } else {
                /* Alt 6 (\s+(?!\S)) or Alt 7 (\s+): if not at end of row and >= 2 chars, backtrack 1 char. */
                if (j < n && last_char_start > i) j = last_char_start;
                word_end = next_i = j;
            }
        }

    emit_uni:
        if (__builtin_expect(word_end - i > BPE_MAX_WORD_BYTES, 0)) {
            *fb_reason = BPE_FB_WORD_TOO_LONG;
            return 1;
        }
        if (bpe_emit_word(m, w, sink, t + i, word_end - i, row_end) != 0) return -1;
        if (__builtin_expect(trailing_added_id >= 0, 0)) {
            if (bpe_sink_push1(sink, trailing_added_id) != 0) return -1;
        }
        i = next_i;
    }
    return 0;
}

/* ---- Single-thread range encoder (core unit called by bpe_encode_chunks and future P2) ---- */

int32_t bpe_encode_range(
    const bpe_model_t       *m,
    bpe_worker_t            *w,
    const bpe_str_t         *rows,
    const bpe_encode_opts_t *opts,
    bpe_chunk_out_t         *out
) {
    if (!m || !w || !opts || !out || out->row_begin < 0 || out->row_end < out->row_begin ||
        out->ids_cap < 0 || out->fallback_cap < 0 || opts->n_eos < 0 ||
        (opts->n_eos > 0 && !opts->eos)) {
        if (out) out->status = BPE_ERR_ARGS;
        return BPE_ERR_ARGS;
    }

    int64_t n_rows = out->row_end - out->row_begin;
    if (n_rows > 0 && (!rows || !out->offsets)) {
        out->status = BPE_ERR_ARGS;
        return BPE_ERR_ARGS;
    }
    if (out->ids_cap > 0 && !out->ids) {
        out->status = BPE_ERR_ARGS;
        return BPE_ERR_ARGS;
    }
    if (out->fallback_cap > 0 && !out->fallback_rows) {
        out->status = BPE_ERR_ARGS;
        return BPE_ERR_ARGS;
    }

    out->ids_len          = 0;
    out->n_fallback       = 0;
    out->n_empty          = 0;
    out->rows_done        = 0;
    out->longest_uncut    = 0;
    out->has_invalid_utf8 = 0;
    out->status           = BPE_OK;

    if (out->offsets) out->offsets[0] = 0;
    if (n_rows == 0) return BPE_OK;

    /* Clamp effective capacity to INT32_MAX so Arrow ListArray int32 offsets can never overflow. */
    int64_t safe_ids_cap = out->ids_cap < (int64_t)INT32_MAX ? out->ids_cap : (int64_t)INT32_MAX;

    for (int64_t k = 0; k < n_rows; k++) {
        int64_t r = out->row_begin + k;
        const uint8_t *ptr = rows[r].ptr;
        int64_t len = rows[r].len;

        /* Empty or NULL row: writes 0 tokens (no EOS), matching Halo's text bake & encode_batch_fast. */
        if (len <= 0 || !ptr) {
            out->n_empty++;
            out->offsets[k + 1] = (int32_t)out->ids_len;
            out->rows_done = k + 1;
            continue;
        }

        /* Fallback-mode added tokens: if row contains any added token (or normalized added tokens
         * exist), send whole row to Rust fallback. */
        if (__builtin_expect(m->added_mode == BPE_ADDED_MODE_FALLBACK, 0)) {
            if (bpe_holds_fallback_added(m, ptr, len)) {
                if (out->n_fallback < out->fallback_cap) {
                    out->fallback_rows[out->n_fallback] = r;
                    if (out->fallback_reasons) out->fallback_reasons[out->n_fallback] = BPE_FB_ADDED_TOKEN;
                } else {
                    out->status = BPE_ERR_FALLBACK_CAP;
                    return out->status;
                }
                out->n_fallback++;
                out->offsets[k + 1] = (int32_t)out->ids_len;
                out->rows_done = k + 1;
                continue;
            }
        }

        uint32_t scan_flags = bpe_scan_ascii_lt_dispatch(m, ptr, len);
        int check_lt = (m->added_mode == BPE_ADDED_MODE_LT_INLINE) && ((scan_flags & BPE_SCAN_HAS_LT) != 0);

        bpe_row_sink_t sink = {
            .ids       = out->ids,
            .ids_cap   = safe_ids_cap,
            .row_start = out->ids_len,
            .write_pos = out->ids_len,
            .uncut_len = 0,
            .cap       = opts->cap,
            .has_cap   = opts->has_cap,
            .err       = BPE_OK,
        };

        uint8_t fb_reason = BPE_FB_NONE;
        int rc;
        if (__builtin_expect((scan_flags & BPE_SCAN_NON_ASCII) == 0 && !check_lt, 1)) {
            rc = bpe_lex_ascii_plain(m, w, &sink, ptr, len, &fb_reason);
        } else {
            rc = bpe_lex_unicode(m, w, &sink, ptr, len, opts, check_lt, &fb_reason);
        }

        if (__builtin_expect(rc < 0, 0)) {
            /* Buffer overflow or OOM: rewind current row cleanly and report completed prefix. */
            out->status = sink.err ? sink.err : BPE_ERR_NOMEM;
            return out->status;
        }

        if (__builtin_expect(rc > 0, 0)) {
            /* Whole-row fallback (NFC_UNSAFE, invalid UTF-8, encode_special_tokens, or huge word):
             * rewind partial writes for row r and record row index for Rust/Python fallback. */
            if (fb_reason == BPE_FB_INVALID_UTF8) out->has_invalid_utf8 = 1;
            if (out->n_fallback < out->fallback_cap) {
                out->fallback_rows[out->n_fallback] = r;
                if (out->fallback_reasons) out->fallback_reasons[out->n_fallback] = fb_reason;
            } else {
                out->status = BPE_ERR_FALLBACK_CAP;
                return out->status;
            }
            out->n_fallback++;
            out->offsets[k + 1] = (int32_t)out->ids_len;
            out->rows_done = k + 1;
            continue;
        }

        /* Row encoded completely in C: finalize truncation (for negative cap) and append EOS. */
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
                out->status = BPE_ERR_OVERFLOW;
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

    return BPE_OK;
}

/* ---- Multi-thread chunk dispatcher (pthreads with atomic work-stealing) ---- */

typedef struct {
    const bpe_model_t       *m;
    const bpe_str_t         *rows;
    const bpe_encode_opts_t *opts;
    bpe_chunk_out_t         *chunks;
    int32_t                  n_chunks;
    atomic_int               next_chunk;
} bpe_batch_ctx_t;

typedef struct {
    bpe_batch_ctx_t *ctx;
    bpe_worker_t    *worker;
} bpe_thread_arg_t;

static void *bpe_chunk_worker_main(void *arg) {
    bpe_thread_arg_t *ta = (bpe_thread_arg_t *)arg;
    bpe_batch_ctx_t *ctx = ta->ctx;
    bpe_worker_t *w = ta->worker;
    for (;;) {
        int32_t idx = atomic_fetch_add_explicit(&ctx->next_chunk, 1, memory_order_relaxed);
        if (idx >= ctx->n_chunks) break;
        bpe_encode_range(ctx->m, w, ctx->rows, ctx->opts, &ctx->chunks[idx]);
    }
    return NULL;
}

int32_t bpe_encode_chunks(
    const bpe_model_t       *m,
    bpe_worker_t *const     *workers,
    int32_t                  n_threads,
    const bpe_str_t         *rows,
    const bpe_encode_opts_t *opts,
    bpe_chunk_out_t         *chunks,
    int32_t                  n_chunks
) {
    if (!m || !opts || n_threads < 1 || n_chunks < 0 || (n_chunks > 0 && !chunks)) {
        return BPE_ERR_ARGS;
    }
    if (n_chunks == 0) return BPE_OK;

    int32_t active = n_threads < n_chunks ? n_threads : n_chunks;
    bpe_worker_t **owned = NULL;
    bpe_worker_t *const *wlist = workers;

    if (!wlist) {
        owned = (bpe_worker_t **)calloc((size_t)active, sizeof(bpe_worker_t *));
        if (!owned) return BPE_ERR_NOMEM;
        for (int32_t t = 0; t < active; t++) {
            owned[t] = bpe_worker_create();
            if (!owned[t]) {
                for (int32_t j = 0; j < t; j++) bpe_worker_free(owned[j]);
                free(owned);
                return BPE_ERR_NOMEM;
            }
        }
        wlist = owned;
    } else {
        for (int32_t t = 0; t < active; t++) {
            if (!wlist[t]) return BPE_ERR_ARGS;
        }
    }

    if (active == 1) {
        int32_t first_err = BPE_OK;
        for (int32_t c = 0; c < n_chunks; c++) {
            int32_t rc = bpe_encode_range(m, wlist[0], rows, opts, &chunks[c]);
            if (rc != BPE_OK && first_err == BPE_OK) first_err = rc;
        }
        if (owned) {
            bpe_worker_free(owned[0]);
            free(owned);
        }
        return first_err;
    }

    bpe_batch_ctx_t ctx = {
        .m        = m,
        .rows     = rows,
        .opts     = opts,
        .chunks   = chunks,
        .n_chunks = n_chunks,
    };
    atomic_init(&ctx.next_chunk, 0);

    pthread_t *threads = (pthread_t *)calloc((size_t)active, sizeof(pthread_t));
    uint8_t   *started = (uint8_t *)calloc((size_t)active, 1);
    bpe_thread_arg_t *targs = (bpe_thread_arg_t *)calloc((size_t)active, sizeof(bpe_thread_arg_t));
    if (!threads || !started || !targs) {
        free(threads); free(started); free(targs);
        if (owned) {
            for (int32_t t = 0; t < active; t++) bpe_worker_free(owned[t]);
            free(owned);
        }
        return BPE_ERR_NOMEM;
    }

    for (int32_t t = 0; t < active; t++) {
        targs[t].ctx    = &ctx;
        targs[t].worker = wlist[t];
    }
    for (int32_t t = 1; t < active; t++) {
        started[t] = (pthread_create(&threads[t], NULL, bpe_chunk_worker_main, &targs[t]) == 0) ? 1 : 0;
    }
    /* Calling thread acts as worker 0; atomic claiming guarantees all chunks finish even if
     * some pthread_create call fails. */
    bpe_chunk_worker_main(&targs[0]);

    for (int32_t t = 1; t < active; t++) {
        if (started[t]) pthread_join(threads[t], NULL);
    }

    free(threads);
    free(started);
    free(targs);
    if (owned) {
        for (int32_t t = 0; t < active; t++) bpe_worker_free(owned[t]);
        free(owned);
    }

    int32_t first_err = BPE_OK;
    for (int32_t c = 0; c < n_chunks; c++) {
        if (chunks[c].status != BPE_OK && first_err == BPE_OK) first_err = chunks[c].status;
    }
    return first_err;
}

/* ---- Worker lifecycle ---- */

bpe_worker_t *bpe_worker_create(void) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64, sizeof(bpe_worker_t)) != 0 || !ptr) return NULL;
    memset(ptr, 0, sizeof(bpe_worker_t));
    return (bpe_worker_t *)ptr;
}

void bpe_worker_reset_cache(bpe_worker_t *w) {
    if (!w) return;
    memset(w->cache, 0, sizeof(w->cache));
}

void bpe_worker_free(bpe_worker_t *w) {
    if (!w) return;
    free(w->symbols);
    free(w->queue);
    free(w);
}

/* ---- Model construction & parallel VocabSlot builder ---- */

static int bpe_cmp_added_desc_len(const void *pa, const void *pb) {
    const bpe_added_entry_t *a = (const bpe_added_entry_t *)pa;
    const bpe_added_entry_t *b = (const bpe_added_entry_t *)pb;
    if (b->len != a->len) return (b->len > a->len) ? 1 : -1;
    if (a->id != b->id) return (a->id < b->id) ? -1 : 1;
    return 0;
}

static uint64_t bpe_pow2_for_load75(uint64_t n) {
    /* Smallest power of 2 >= n + n/3 + 16 (load factor <= 75%).
     * For Qwen3 (151,387 entries), 151,387 + 50,462 + 16 = 201,865 -> 262,144 slots = 4 MiB. */
    uint64_t need = n + (n / 3u) + 16u;
    uint64_t cap = 16u;
    while (cap < need) {
        if (cap > (UINT64_MAX >> 1)) return 0;
        cap <<= 1;
    }
    return cap;
}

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
) {
    if (!byte_ids || n_merges < 0 || n_added < 0 || !u16_stage1 || !u16_stage2 || u16_n_blocks == 0) {
        return NULL;
    }
    if (n_merges > 0 && (!merge_left || !merge_right || !merge_out)) return NULL;
    if (n_added > 0 && (!added_offsets || !added_ids)) return NULL;

    /* Validate stage1 indices before copying so runtime Unicode lookups are provably in-bounds. */
    for (uint32_t i = 0; i < BPE_U16_STAGE1_SIZE; i++) {
        if ((uint32_t)u16_stage1[i] >= u16_n_blocks) return NULL;
    }

    bpe_model_t *m = (bpe_model_t *)calloc(1, sizeof(bpe_model_t));
    if (!m) return NULL;

    m->nfc_mask      = has_nfc ? BPE_FLAG_NFC_UNSAFE : 0u;
    m->added_len1_id = -1;
    m->added_single_first = -1;

#if BPE_HAVE_X86_AVX2_TARGET
    __builtin_cpu_init();
    m->use_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    m->use_avx2 = 0;
#endif

    for (int c = 0; c < 128; c++) {
        int is_letter = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        m->ascii_class[c] = is_letter ? BPE_CLS_LETTER
                          : (c >= '0' && c <= '9') ? BPE_CLS_NUMBER
                          : (c == '\r' || c == '\n') ? BPE_CLS_NEWLINE
                          : (c == ' ' || (c >= '\t' && c <= '\f')) ? BPE_CLS_SPACE
                          : BPE_CLS_OTHER;
    }
    memcpy(m->byte_ids, byte_ids, 256 * sizeof(int32_t));

    /* Copy 2-stage Unicode 16.0 table so caller need not pin table memory. */
    size_t s2_bytes = (size_t)u16_n_blocks * BPE_U16_BLOCK_SIZE;
    m->u16_stage1 = (uint8_t *)malloc(BPE_U16_STAGE1_SIZE);
    m->u16_stage2 = (uint8_t *)malloc(s2_bytes);
    if (!m->u16_stage1 || !m->u16_stage2) {
        bpe_model_free(m);
        return NULL;
    }
    memcpy(m->u16_stage1, u16_stage1, BPE_U16_STAGE1_SIZE);
    memcpy(m->u16_stage2, u16_stage2, s2_bytes);
    m->u16_n_blocks = u16_n_blocks;

    /* Build compact merge hash table (4 MiB for Qwen3's 151,387 merges, load factor 57.8%).
     * Duplicate (left, right) pairs overwrite in rank order (last wins, matching tokenizers). */
    uint64_t mcap = bpe_pow2_for_load75((uint64_t)n_merges);
    if (mcap == 0) {
        bpe_model_free(m);
        return NULL;
    }
    m->merges = (bpe_merge_entry_t *)malloc(mcap * sizeof(bpe_merge_entry_t));
    if (!m->merges) {
        bpe_model_free(m);
        return NULL;
    }
    m->merge_mask = mcap - 1u;
    memset(m->merges, 0xff, mcap * sizeof(bpe_merge_entry_t));
    for (int64_t r = 0; r < n_merges; r++) {
        uint64_t key = ((uint64_t)(uint32_t)merge_left[r] << 32) | (uint32_t)merge_right[r];
        uint64_t h = bpe_mix64(key) & m->merge_mask;
        while (m->merges[h].key != UINT64_MAX && m->merges[h].key != key) {
            h = (h + 1u) & m->merge_mask;
        }
        m->merges[h] = (bpe_merge_entry_t){key, (int32_t)r, merge_out[r]};
    }

    /* Inspect & index added tokens; verify the '<' plain-ASCII assumption for inline folding. */
    if (n_added == 0) {
        m->added_mode = BPE_ADDED_MODE_NONE;
        return m;
    }

    int32_t total_added_bytes = added_offsets[n_added];
    if (total_added_bytes < 0 || (total_added_bytes > 0 && !added_bytes)) {
        bpe_model_free(m);
        return NULL;
    }
    m->added_bytes = (uint8_t *)malloc((size_t)total_added_bytes + 1u);
    m->added_entries = (bpe_added_entry_t *)calloc((size_t)n_added, sizeof(bpe_added_entry_t));
    if (!m->added_bytes || !m->added_entries) {
        bpe_model_free(m);
        return NULL;
    }
    if (total_added_bytes > 0) memcpy(m->added_bytes, added_bytes, (size_t)total_added_bytes);
    m->added_bytes[total_added_bytes] = 0;
    m->n_added = n_added;

    int all_lt_plain_ascii = 1;
    int distinct_first = 0;
    const uint8_t complex_flags = BPE_ADDED_FLAG_NORMALIZED | BPE_ADDED_FLAG_LSTRIP |
                                  BPE_ADDED_FLAG_RSTRIP | BPE_ADDED_FLAG_SINGLE_WORD;

    for (int32_t a = 0; a < n_added; a++) {
        int32_t off = added_offsets[a];
        int32_t end = added_offsets[a + 1];
        if (off < 0 || end < off || end > total_added_bytes) {
            bpe_model_free(m);
            return NULL;
        }
        int32_t alen = end - off;
        uint8_t fl = added_flags ? added_flags[a] : 0u;
        m->added_entries[a] = (bpe_added_entry_t){off, alen, added_ids[a], fl};

        if (fl & BPE_ADDED_FLAG_NORMALIZED) m->added_has_normalized = 1;
        if (alen == 0) {
            /* Empty added tokens are ignored by tokenizers; keep safe. */
            continue;
        }
        uint8_t first = m->added_bytes[off];
        if (!m->added_first[first]) {
            m->added_first[first] = 1;
            distinct_first++;
            m->added_single_first = (distinct_first == 1) ? (int32_t)first : -1;
        }
        if ((fl & complex_flags) != 0 || first != '<') {
            all_lt_plain_ascii = 0;
        } else {
            for (int32_t j = 0; j < alen; j++) {
                if (m->added_bytes[off + j] >= 0x80u) {
                    all_lt_plain_ascii = 0;
                    break;
                }
            }
        }
    }

    qsort(m->added_entries, (size_t)n_added, sizeof(bpe_added_entry_t), bpe_cmp_added_desc_len);

    if (all_lt_plain_ascii) {
        /* Bucket added tokens (len >= 2) by second byte, descending length inside each bucket. */
        uint16_t bkt_counts[256] = {0};
        uint32_t total_len2 = 0;
        for (int32_t a = 0; a < n_added; a++) {
            int32_t alen = m->added_entries[a].len;
            if (alen == 1) {
                if (m->added_len1_id < 0) {
                    m->added_len1_id    = m->added_entries[a].id;
                    m->added_len1_flags = m->added_entries[a].flags;
                }
            } else if (alen >= 2) {
                uint8_t b1 = m->added_bytes[m->added_entries[a].offset + 1];
                if (bkt_counts[b1] == UINT16_MAX || total_len2 >= UINT16_MAX) {
                    all_lt_plain_ascii = 0;
                    break;
                }
                bkt_counts[b1]++;
                total_len2++;
            }
        }
        if (all_lt_plain_ascii) {
            if (total_len2 > 0) {
                m->added_by_second = (bpe_added_entry_t *)malloc(total_len2 * sizeof(bpe_added_entry_t));
                if (!m->added_by_second) {
                    bpe_model_free(m);
                    return NULL;
                }
            }
            uint16_t cursor[256];
            uint16_t run = 0;
            for (int b = 0; b < 256; b++) {
                m->added_bkt_start[b] = run;
                m->added_bkt_count[b] = bkt_counts[b];
                m->added_second[b]    = bkt_counts[b] > 0 ? 1u : 0u;
                cursor[b]             = run;
                run                   = (uint16_t)(run + bkt_counts[b]);
            }
            /* added_entries is already sorted by descending len, so preserving order keeps
             * descending len within every bucket (ensuring LeftmostLongest on first hit). */
            for (int32_t a = 0; a < n_added; a++) {
                if (m->added_entries[a].len >= 2) {
                    uint8_t b1 = m->added_bytes[m->added_entries[a].offset + 1];
                    m->added_by_second[cursor[b1]++] = m->added_entries[a];
                }
            }
            m->added_mode = BPE_ADDED_MODE_LT_INLINE;
        } else {
            m->added_mode = BPE_ADDED_MODE_FALLBACK;
        }
    } else {
        m->added_mode = BPE_ADDED_MODE_FALLBACK;
    }

    return m;
}

typedef struct {
    const bpe_model_t *m;
    const uint8_t     *tokens;
    const int64_t     *offsets;
    const int32_t     *ids;
    uint8_t           *is_self;
    int64_t            start;
    int64_t            end;
    int32_t            err;
} bpe_self_task_t;

static void *bpe_verify_self_worker(void *arg) {
    bpe_self_task_t *task = (bpe_self_task_t *)arg;
    bpe_worker_t *w = bpe_worker_create();
    if (!w) {
        task->err = BPE_ERR_NOMEM;
        return NULL;
    }
    for (int64_t k = task->start; k < task->end; k++) {
        int64_t off = task->offsets[k];
        int64_t len = task->offsets[k + 1] - off;
        if (len < 2 || len > BPE_VOCAB_MAX_KEY_LEN) continue;
        int rc = bpe_is_self_token(task->m, w, task->tokens + off, len, task->ids[k]);
        if (rc < 0) {
            task->err = rc;
            break;
        }
        task->is_self[k] = (uint8_t)rc;
    }
    bpe_worker_free(w);
    return NULL;
}

int64_t bpe_model_build_vocab(
    bpe_model_t   *m,
    const uint8_t *tokens,
    const int64_t *offsets,
    const int32_t *ids,
    int64_t        n_tokens,
    int32_t        n_threads
) {
    if (!m || n_tokens < 0 || (n_tokens > 0 && (!tokens || !offsets || !ids))) {
        return BPE_ERR_ARGS;
    }
    if (n_threads < 1) n_threads = 1;

    uint64_t n_multi = 0;
    uint64_t max_arena_bytes = 0;
    for (int64_t k = 0; k < n_tokens; k++) {
        int64_t len = offsets[k + 1] - offsets[k];
        if (len < 0) return BPE_ERR_ARGS;
        if (len >= 2 && len <= BPE_VOCAB_MAX_KEY_LEN) {
            n_multi++;
            if (len > BPE_L1_KEY_MAX) max_arena_bytes += (uint64_t)len;
        }
    }
    if (max_arena_bytes > (uint64_t)UINT32_MAX) return BPE_ERR_NOMEM;

    uint8_t *is_self = (uint8_t *)calloc(n_tokens > 0 ? (size_t)n_tokens : 1u, 1);
    if (!is_self) return BPE_ERR_NOMEM;

    /* Phase 1: parallel BPE self-token verification across n_threads pthreads. */
    int32_t use_threads = n_threads;
    int64_t max_useful = (n_tokens / 1024) + 1;
    if ((int64_t)use_threads > max_useful) use_threads = (int32_t)max_useful;
    if (use_threads < 1) use_threads = 1;

    int32_t verify_err = BPE_OK;
    if (use_threads == 1) {
        bpe_self_task_t task = {m, tokens, offsets, ids, is_self, 0, n_tokens, BPE_OK};
        bpe_verify_self_worker(&task);
        verify_err = task.err;
    } else {
        pthread_t       *ths = (pthread_t *)calloc((size_t)use_threads, sizeof(pthread_t));
        uint8_t         *st  = (uint8_t *)calloc((size_t)use_threads, 1);
        bpe_self_task_t *ts  = (bpe_self_task_t *)calloc((size_t)use_threads, sizeof(bpe_self_task_t));
        if (!ths || !st || !ts) {
            free(ths); free(st); free(ts); free(is_self);
            return BPE_ERR_NOMEM;
        }
        int64_t chunk = (n_tokens + use_threads - 1) / use_threads;
        for (int32_t t = 0; t < use_threads; t++) {
            int64_t s = (int64_t)t * chunk;
            int64_t e = s + chunk;
            if (s > n_tokens) s = n_tokens;
            if (e > n_tokens) e = n_tokens;
            ts[t] = (bpe_self_task_t){m, tokens, offsets, ids, is_self, s, e, BPE_OK};
        }
        for (int32_t t = 1; t < use_threads; t++) {
            st[t] = (pthread_create(&ths[t], NULL, bpe_verify_self_worker, &ts[t]) == 0) ? 1 : 0;
            if (!st[t]) bpe_verify_self_worker(&ts[t]);
        }
        bpe_verify_self_worker(&ts[0]);
        for (int32_t t = 1; t < use_threads; t++) {
            if (st[t]) pthread_join(ths[t], NULL);
            if (ts[t].err != BPE_OK && verify_err == BPE_OK) verify_err = ts[t].err;
        }
        if (ts[0].err != BPE_OK && verify_err == BPE_OK) verify_err = ts[0].err;
        free(ths); free(st); free(ts);
    }

    if (verify_err != BPE_OK) {
        free(is_self);
        return verify_err;
    }

    /* Phase 2: pack into compact 4 MiB 16-byte VocabSlot table + arena for len > 8. */
    uint64_t vcap = bpe_pow2_for_load75(n_multi);
    if (vcap == 0) {
        free(is_self);
        return BPE_ERR_NOMEM;
    }
    bpe_vocab_slot_t *vtbl = (bpe_vocab_slot_t *)calloc(vcap, sizeof(bpe_vocab_slot_t));
    uint8_t *arena = (uint8_t *)malloc(max_arena_bytes > 0 ? (size_t)max_arena_bytes : 1u);
    if (!vtbl || !arena) {
        free(vtbl); free(arena); free(is_self);
        return BPE_ERR_NOMEM;
    }

    const uint8_t *tok_end = n_tokens > 0 ? (tokens + offsets[n_tokens]) : tokens;
    uint64_t vmask = vcap - 1u;
    uint64_t arena_used = 0;
    int64_t n_self_stored = 0;

    for (int64_t k = 0; k < n_tokens; k++) {
        int64_t off = offsets[k];
        int64_t len = offsets[k + 1] - off;
        if (len < 2 || len > BPE_VOCAB_MAX_KEY_LEN) continue;

        const uint8_t *p = tokens + off;
        uint32_t self_bit = is_self[k] ? BPE_VOCAB_META_IS_SELF : 0u;

        if (len <= BPE_L1_KEY_MAX) {
            uint64_t key = bpe_load_key8(p, len, tok_end);
            uint64_t h = bpe_hash_u64(key, (uint32_t)len);
            for (uint64_t slot = h & vmask;; slot = (slot + 1u) & vmask) {
                uint32_t meta = vtbl[slot].meta;
                if (meta == 0) {
                    vtbl[slot].u.inline_bytes = key;
                    vtbl[slot].id             = (uint32_t)ids[k];
                    vtbl[slot].meta           = (uint32_t)len | self_bit;
                    if (self_bit) n_self_stored++;
                    break;
                }
                if ((meta & BPE_VOCAB_LEN_MASK) == (uint32_t)len && vtbl[slot].u.inline_bytes == key) {
                    /* Duplicate decoded bytes (e.g. non-ByteLevel vocab char replaced with '?'):
                     * an is_self=1 entry always wins; an is_self=0 entry never clobbers is_self=1. */
                    if (self_bit && !(meta & BPE_VOCAB_META_IS_SELF)) {
                        vtbl[slot].id   = (uint32_t)ids[k];
                        vtbl[slot].meta = (uint32_t)len | BPE_VOCAB_META_IS_SELF;
                        n_self_stored++;
                    }
                    break;
                }
            }
        } else {
            uint64_t h = bpe_hash_bytes_long(p, len);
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
                if ((meta & BPE_VOCAB_LEN_MASK) == (uint32_t)len &&
                    vtbl[slot].u.ext.hash32 == h32 &&
                    memcmp(arena + vtbl[slot].u.ext.arena_off, p, (size_t)len) == 0) {
                    if (self_bit && !(meta & BPE_VOCAB_META_IS_SELF)) {
                        vtbl[slot].id   = (uint32_t)ids[k];
                        vtbl[slot].meta = (uint32_t)len | BPE_VOCAB_META_IS_SELF;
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

void bpe_model_free(bpe_model_t *m) {
    if (!m) return;
    free(m->u16_stage1);
    free(m->u16_stage2);
    free(m->merges);
    free(m->vocab);
    free(m->vocab_arena);
    free(m->added_bytes);
    free(m->added_entries);
    free(m->added_by_second);
    free(m);
}

int32_t bpe_model_added_mode(const bpe_model_t *m) {
    return m ? m->added_mode : BPE_ADDED_MODE_NONE;
}

int32_t bpe_model_uses_avx2(const bpe_model_t *m) {
    return m ? m->use_avx2 : 0;
}

void bpe_model_set_avx2(bpe_model_t *m, int32_t enable) {
    if (!m) return;
#if BPE_HAVE_X86_AVX2_TARGET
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

uint64_t bpe_model_vocab_table_bytes(const bpe_model_t *m) {
    if (!m || !m->vocab) return 0;
    return (m->vocab_mask + 1u) * sizeof(bpe_vocab_slot_t);
}

uint64_t bpe_model_merge_table_bytes(const bpe_model_t *m) {
    if (!m || !m->merges) return 0;
    return (m->merge_mask + 1u) * sizeof(bpe_merge_entry_t);
}

void bpe_build_str_views(
    const uint8_t *data,
    const int64_t *starts,
    const int64_t *ends,
    int64_t        n_rows,
    bpe_str_t     *out_rows
) {
    for (int64_t r = 0; r < n_rows; r++) {
        out_rows[r].ptr = data + starts[r];
        out_rows[r].len = ends[r] - starts[r];
    }
}

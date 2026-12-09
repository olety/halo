/* byte_level_bpe.c — byte-level BPE with a regex Split pre-tokenizer over Unicode 16.0 character classes (C11).
 *
 * Reproduces tokenizers' encode (no special tokens added) for byte-level BPE tokenizers whose pre-tokenizer is one of
 * three Split regexes (Qwen2's, o200k's, Tekken's) followed by a ByteLevel step without its own regex, with merges
 * applied (ignore_merges = 0) or a whole-word vocabulary hit first (ignore_merges = 1):
 *   1. a 128 KiB per-thread direct-mapped cache of words to their ids, probed first;
 *   2. a shared table of vocabulary entries (16-byte slots);
 *   3. tokenizers' Word::merge_all: a (rank, pos) min-heap with its stale-entry rule;
 *   4. a lexer per regex over a two-stage class table, bit 7 marking code points NFC may change: a row holding one
 *      (when the tokenizer normalizes with NFC) or invalid UTF-8 rewinds and goes whole to the caller's fallback;
 *   5. plain ASCII added tokens matched in the lexer, leftmost-longest, through a flat sorted-edge trie;
 *   6. an AVX2 ASCII/trigger pre-scan picked at run time, with a scalar twin giving the same bits.
 */
#define _POSIX_C_SOURCE 200809L

#include "byte_level_bpe.h"

/* The lexers a build holds: byte_level_bpe.py builds one family's (BPE_FAMILY_QWEN2=1 BPE_FAMILY_CASED=0, or the
 * other way round), so the compiler never sees the other's; a build without either macro holds both. */
#ifndef BPE_FAMILY_QWEN2
#define BPE_FAMILY_QWEN2 1
#endif
#ifndef BPE_FAMILY_CASED
#define BPE_FAMILY_CASED 1
#endif

/* The units a compile holds, bit u for unit u: byte_level_bpe.py compiles a build's groups of units at once and links
 * them, so the build waits for its slowest compile, not for their sum. BPE_UNITS 0 (unset) holds everything, as one
 * compile; unit 1 is the range encoder, the chunk pool and its workers; 2 the model build; 3 the Qwen2 ASCII lexer; 4
 * the Qwen2 Unicode lexer; 5 the cased family's ASCII lexers; 6 o200k's Unicode lexer; 7 Tekken's; 8 the vocabulary's
 * build and check; 9 the merge and the shared long-word cache. Every compile holds the shared helpers, and the compiler
 * emits only those its own code calls. A function one unit defines for another (BPE_CROSS_UNIT) is a hidden symbol. */
#ifndef BPE_UNITS
#define BPE_UNITS 0
#endif
#define BPE_UNIT_HOLDS(u) (BPE_UNITS == 0 || ((BPE_UNITS >> (u)) & 1))
#if BPE_UNITS == 0
#define BPE_CROSS_UNIT static
#else
#define BPE_CROSS_UNIT __attribute__((visibility("hidden")))
#endif

/* Each unit reads only the system headers its own code needs: a C library header pulls dozens of others into every
 * compile, and the units compile at once at the start of a bake (pthread.h alone is 39 files, +38 ms a unit at six at
 * once; stdlib.h and limits.h most of 22 ms more). Only the units that start threads include pthread.h, only those with
 * atomics stdatomic.h (the compiler's own). string.h stays, with the compiler's fortified forms of its calls; the
 * allocator and qsort are declared here with the attributes glibc gives them, so the code compiles as with stdlib.h. */
#if BPE_UNIT_HOLDS(1) || BPE_UNIT_HOLDS(8)
#include <pthread.h>
#endif
#if BPE_UNIT_HOLDS(1) || BPE_UNIT_HOLDS(9)
#include <stdatomic.h>
#endif
#include <string.h>
void *malloc(size_t size) __attribute__((__nothrow__, __leaf__, __malloc__, __alloc_size__(1), __warn_unused_result__));
void *calloc(size_t count, size_t size)
    __attribute__((__nothrow__, __leaf__, __malloc__, __alloc_size__(1, 2), __warn_unused_result__));
void *realloc(void *pointer, size_t size)
    __attribute__((__nothrow__, __leaf__, __warn_unused_result__, __alloc_size__(2)));
void free(void *pointer) __attribute__((__nothrow__, __leaf__));
int posix_memalign(void **pointer, size_t alignment, size_t size)
    __attribute__((__nothrow__, __leaf__, __nonnull__(1), __warn_unused_result__));
void qsort(void *base, size_t count, size_t size, int (*compare)(const void *, const void *))
    __attribute__((__nonnull__(1, 4)));

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
typedef char bpe_v32c __attribute__((vector_size(32)));
#define BPE_HAVE_X86_AVX2_TARGET 1
#else
#define BPE_HAVE_X86_AVX2_TARGET 0
#endif

/* ---- 128 KiB per-thread direct-mapped 16-byte inline multi-token cache ---- */
#define BPE_L1_CACHE_MASK  (BPE_L1_CACHE_SLOTS - 1u)
#define BPE_L1_KEY_MAX     8
#define BPE_L1_TOK_MAX     3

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

/* ---- Shared compact 16-byte VocabSlot table with is_self bit ---- */
#define BPE_VOCAB_LEN_MASK      0xFFFFu
#define BPE_VOCAB_META_IS_SELF  (1u << 16)
#define BPE_VOCAB_MAX_KEY_LEN   65535

typedef struct {
    union {
        uint64_t inline_bytes;
        struct {
            uint32_t arena_off;
            uint32_t hash32;
        } ext;
    } u;
    uint32_t id;
    uint32_t meta; /* bits 0..15: len (0=empty); bit 16: IS_SELF (or unconditional when ignore_merges=1) */
} bpe_vocab_slot_t;

_Static_assert(sizeof(bpe_vocab_slot_t) == 16, "bpe_vocab_slot_t must be 16 bytes");

/* A byte the ASCII word cut does not read past (ascii_cut_class): outside every lexer's class range. */
#define BPE_CUT_STOP 8u

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
typedef unsigned char bpe_v16u __attribute__((vector_size(16)));
typedef char          bpe_v16c __attribute__((vector_size(16)));
#endif

/* The end of the run from t[j] of bytes b with (b | fold) - first < 26: the ASCII letters for fold 0x20 and first 'a', the
 * capitals or the small letters for fold 0 and first 'A' or 'a'. Sixteen bytes at a time where they lie inside t[0..n). */
static inline int64_t bpe_ascii_letter_run_end(const uint8_t *t, int64_t j, int64_t n, uint8_t fold, uint8_t first) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    for (; j + 16 <= n; j += 16) {
        bpe_v16u v;
        memcpy(&v, t + j, 16);
        bpe_v16u offset = (v | fold) - first;
        unsigned outside = ~(unsigned)__builtin_ia32_pmovmskb128((bpe_v16c)(offset < 26)) & 0xFFFFu;
        if (outside) return j + __builtin_ctz(outside);
    }
#endif
    while (j < n && (uint8_t)((t[j] | fold) - first) < 26) j++;
    return j;
}

/* ---- Merge hash table & BPE Word::merge_all structures ---- */
#define BPE_STACK_MERGE_MAX 128
#define BPE_MAX_WORD_BYTES  (INT32_MAX / 4)

typedef struct {
    uint64_t key;    /* ((uint64_t)(uint32_t)left << 32) | (uint32_t)right; UINT64_MAX = empty */
    int32_t  rank;
    int32_t  merged;
} bpe_merge_entry_t;

_Static_assert(sizeof(bpe_merge_entry_t) == 16, "bpe_merge_entry_t must be 16 bytes");

/* The compact merge table's entry: left << 40 | right << 20 | rank, every id and rank below 2^20; UINT64_MAX marks an
 * empty slot. A word of at most BPE_SCAN_MERGE_MAX bytes merges over it by a scan of its pairs instead of the queue. */
#define BPE_PAIR_ID_BITS    20
#define BPE_PAIR_ID_MASK    ((1u << BPE_PAIR_ID_BITS) - 1u)
#define BPE_SCAN_MERGE_MAX  64

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
    int32_t len;
} bpe_symbol_t;

typedef struct {
    int32_t rank;
    int32_t pos;
    int32_t merged;
} bpe_queued_merge_t;

/* ---- Added-token descriptor & compact flat sorted-edge ASCII trie ---- */
typedef struct {
    int32_t offset;
    int32_t len;
    int32_t id;
    uint8_t flags;
} bpe_added_entry_t;

typedef struct {
    int32_t  match_id;    /* >= 0 if this node ends an added token, else -1 */
    uint32_t edge_start;  /* index into m->trie_edges */
    uint16_t edge_count;  /* number of outgoing edges (sorted by ch) */
    uint8_t  match_flags;
    uint8_t  pad;
} bpe_trie_node_t;

typedef struct {
    uint8_t  ch;
    uint8_t  pad[3];
    uint32_t next_node;
} bpe_trie_edge_t;

/* ---- Immutable shared model ---- */
struct bpe_model {
    uint8_t            ascii_class[128];
    uint8_t            nfc_mask;
    int32_t            pattern;
    int32_t            ignore_merges;
    int32_t            use_avx2;
    int32_t            added_mode;

    uint8_t           *u16_stage1;
    uint8_t           *u16_stage2;
    uint32_t           u16_n_blocks;

    /* NFC quick-check table (bpe_model_attach_nfc_check), or NULL: a row with an NFC_UNSAFE code point it proves NFC is
     * lexed as it is instead of being left to the caller. */
    uint8_t           *nfc_stage1;
    uint8_t           *nfc_stage2;
    uint32_t           nfc_n_blocks;
    uint32_t           nfc_n_pairs;
    uint64_t          *nfc_pairs;    /* first << 21 | second of the primary composites whose second is MAYBE, sorted */
    uint32_t          *nfc_starters; /* cp << 8 | the highest rank of its decomposition's non-starters, sorted by cp */
    uint32_t           nfc_n_starters;

    int32_t            byte_ids[256];

    bpe_merge_entry_t *merges;
    uint64_t           merge_mask;
    /* The merges in 8 bytes an entry (BPE_PAIR_ID_BITS), with merge_mask, in place of merges where every id and rank
     * fits; pair_merged holds each rank's merged id. */
    uint64_t          *pairs;
    int32_t           *pair_merged;

    bpe_vocab_slot_t  *vocab;
    uint64_t           vocab_mask;
    uint8_t           *vocab_arena;
    uint64_t           vocab_arena_size;

    /* Added-token state. */
    uint8_t           *added_bytes;
    bpe_added_entry_t *added_entries;
    int32_t            n_added;
    int32_t            added_has_normalized;

    /* Compact flat sorted-edge trie for BPE_ADDED_MODE_OTHER_INLINE (O(match_len), LeftmostLongest). */
    bpe_trie_node_t   *trie_nodes;
    bpe_trie_edge_t   *trie_edges;
    uint32_t           trie_n_nodes;
    uint32_t           trie_n_edges;

    /* Trigger bytes for pre-scan & fallback detection. */
    uint8_t            added_first[256];
    uint8_t            added_trig[2];
    int32_t            added_n_triggers;
    int32_t            added_single_first; /* >= 0 iff distinct_first == 1, else -1 */

    /* ascii_class over all 256 bytes, every byte past ASCII BPE_CUT_STOP; in [1] also every byte that may start an added
     * token: the classes the ASCII word cut reads in a row without ([0]) or with ([1]) the added-token check. */
    uint8_t            ascii_cut_class[2][256];
};

/* ---- Shared long-word merge cache: one per bpe_encode_chunks call, read and filled by all of its threads ----
 * A word of 9..BPE_WORD_MAX_LEN bytes that is not one vocabulary entry is merged on every occurrence otherwise. An
 * entry holds the uncut ids of exactly one word's merge, so a hit emits what the merge would have emitted, whichever
 * thread merged it first. Entries are written into their thread's own arena, then published into an empty slot by one
 * compare-and-swap; a reader sees a whole entry or none. A slot neighbourhood that is full leaves the word uncached. */
#define BPE_WORD_CACHE_BITS   20u
#define BPE_WORD_CACHE_PROBES 8
#define BPE_WORD_MAX_LEN      64
#define BPE_WORD_MAX_TOKS     32
#define BPE_WORD_ARENA_BLOCK  ((size_t)1 << 20)

typedef struct {
    uint64_t hash;
    int32_t  len;
    int32_t  ntok;
    int32_t  ids[]; /* ntok ids, then the word's len bytes */
} bpe_word_entry_t;

typedef struct {
    _Atomic(bpe_word_entry_t *) *slots;
    uint64_t                     mask;
} bpe_word_cache_t;

typedef struct bpe_word_arena {
    struct bpe_word_arena *next;
    size_t                 used;
    uint8_t                data[];
} bpe_word_arena_t;

/* ---- Per-thread worker scratch (64-byte aligned) ---- */
struct bpe_worker {
    bpe_l1_slot_t       cache[BPE_L1_CACHE_SLOTS]; /* 128 KiB L1 inline cache */
    bpe_symbol_t       *symbols;
    int64_t             symbols_cap;
    bpe_queued_merge_t *queue;
    int64_t             queue_cap;
    const bpe_word_cache_t *word_cache; /* the running bpe_encode_chunks call's, or NULL: no long-word cache */
    bpe_word_arena_t       *word_arena; /* this worker's entries of that call, freed when the call ends */
};

/* ---- Direct output sink for a single row ---- */
typedef struct {
    int32_t *ids;
    int64_t  ids_cap;
    int64_t  row_start;
    int64_t  write_pos;
    int64_t  uncut_len;
    int64_t  cap;
    int32_t  has_cap;
    int32_t  err;
} bpe_row_sink_t;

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

static inline uint64_t bpe_hash_u64(uint64_t key, uint32_t len) {
    return bpe_mix64(key ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL));
}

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

/* ---- Runtime-dispatched AVX2 ASCII + 0/1/2-trigger pre-scan with SWAR scalar twin ---- */

static uint32_t bpe_scan_ascii_0_scalar(const uint8_t *p, int64_t n) {
    uint64_t high_or = 0;
    const uint64_t hi_bit = 0x8080808080808080ULL;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        high_or |= v;
    }
    uint32_t flags = ((high_or & hi_bit) != 0) ? BPE_SCAN_NON_ASCII : 0u;
    for (; i < n; i++) {
        if (p[i] >= 0x80u) flags |= BPE_SCAN_NON_ASCII;
    }
    return flags;
}

static uint32_t bpe_scan_ascii_1_scalar(const uint8_t *p, int64_t n, uint8_t t0) {
    uint64_t high_or = 0;
    uint64_t trig_or = 0;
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
    if ((high_or & hi_bit) != 0) flags |= BPE_SCAN_NON_ASCII;
    if (trig_or != 0)            flags |= BPE_SCAN_HAS_TRIGGER;
    for (; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u) flags |= BPE_SCAN_NON_ASCII;
        if (b == t0)    flags |= BPE_SCAN_HAS_TRIGGER;
    }
    return flags;
}

static uint32_t bpe_scan_ascii_2_scalar(const uint8_t *p, int64_t n, uint8_t t0, uint8_t t1) {
    uint64_t high_or = 0;
    uint64_t trig_or = 0;
    const uint64_t pat0   = 0x0101010101010101ULL * (uint64_t)t0;
    const uint64_t pat1   = 0x0101010101010101ULL * (uint64_t)t1;
    const uint64_t lo_one = 0x0101010101010101ULL;
    const uint64_t hi_bit = 0x8080808080808080ULL;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        high_or |= v;
        uint64_t x0 = v ^ pat0;
        uint64_t x1 = v ^ pat1;
        trig_or |= ((x0 - lo_one) & ~x0 & hi_bit) | ((x1 - lo_one) & ~x1 & hi_bit);
    }
    uint32_t flags = 0;
    if ((high_or & hi_bit) != 0) flags |= BPE_SCAN_NON_ASCII;
    if (trig_or != 0)            flags |= BPE_SCAN_HAS_TRIGGER;
    for (; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u)        flags |= BPE_SCAN_NON_ASCII;
        if (b == t0 || b == t1) flags |= BPE_SCAN_HAS_TRIGGER;
    }
    return flags;
}

#if BPE_UNIT_HOLDS(1)
uint32_t bpe_scan_ascii_lt_scalar(const uint8_t *p, int64_t n) {
    return bpe_scan_ascii_1_scalar(p, n, (uint8_t)'<');
}
#endif

#if BPE_HAVE_X86_AVX2_TARGET
__attribute__((target("avx2")))
static uint32_t bpe_scan_ascii_0_avx2(const uint8_t *p, int64_t n) {
    bpe_v32c high_or = {0};
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        bpe_v32c v;
        memcpy(&v, p + i, 32);
        high_or |= v;
    }
    uint32_t flags = (__builtin_ia32_pmovmskb256(high_or) != 0) ? BPE_SCAN_NON_ASCII : 0u;
    for (; i < n; i++) {
        if (p[i] >= 0x80u) flags |= BPE_SCAN_NON_ASCII;
    }
    return flags;
}

__attribute__((target("avx2")))
static uint32_t bpe_scan_ascii_1_avx2(const uint8_t *p, int64_t n, uint8_t t0) {
    bpe_v32c high_or = {0};
    bpe_v32c trig_or = {0};
    char c0 = (char)t0;
    const bpe_v32c v0 = {
        c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,
        c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0
    };
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        bpe_v32c v;
        memcpy(&v, p + i, 32);
        high_or |= v;
        trig_or |= (bpe_v32c)(v == v0);
    }
    uint32_t flags = 0;
    if (__builtin_ia32_pmovmskb256(high_or) != 0) flags |= BPE_SCAN_NON_ASCII;
    if (__builtin_ia32_pmovmskb256(trig_or) != 0) flags |= BPE_SCAN_HAS_TRIGGER;
    for (; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u) flags |= BPE_SCAN_NON_ASCII;
        if (b == t0)    flags |= BPE_SCAN_HAS_TRIGGER;
    }
    return flags;
}

__attribute__((target("avx2")))
static uint32_t bpe_scan_ascii_2_avx2(const uint8_t *p, int64_t n, uint8_t t0, uint8_t t1) {
    bpe_v32c high_or = {0};
    bpe_v32c trig_or = {0};
    char c0 = (char)t0;
    char c1 = (char)t1;
    const bpe_v32c v0 = {
        c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,
        c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0,c0
    };
    const bpe_v32c v1 = {
        c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,
        c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1,c1
    };
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        bpe_v32c v;
        memcpy(&v, p + i, 32);
        high_or |= v;
        trig_or |= (bpe_v32c)(v == v0) | (bpe_v32c)(v == v1);
    }
    uint32_t flags = 0;
    if (__builtin_ia32_pmovmskb256(high_or) != 0) flags |= BPE_SCAN_NON_ASCII;
    if (__builtin_ia32_pmovmskb256(trig_or) != 0) flags |= BPE_SCAN_HAS_TRIGGER;
    for (; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u)         flags |= BPE_SCAN_NON_ASCII;
        if (b == t0 || b == t1) flags |= BPE_SCAN_HAS_TRIGGER;
    }
    return flags;
}
#endif

#if BPE_UNIT_HOLDS(1)
uint32_t bpe_scan_ascii_triggers_scalar(const bpe_model_t *m, const uint8_t *p, int64_t n) {
    if (!m || m->added_mode != BPE_ADDED_MODE_OTHER_INLINE || m->added_n_triggers == 0) {
        return bpe_scan_ascii_0_scalar(p, n);
    }
    if (m->added_n_triggers == 1) return bpe_scan_ascii_1_scalar(p, n, m->added_trig[0]);
    if (m->added_n_triggers == 2) return bpe_scan_ascii_2_scalar(p, n, m->added_trig[0], m->added_trig[1]);
    uint32_t flags = 0;
    for (int64_t i = 0; i < n; i++) {
        uint8_t b = p[i];
        if (b >= 0x80u)         flags |= BPE_SCAN_NON_ASCII;
        if (m->added_first[b])  flags |= BPE_SCAN_HAS_TRIGGER;
    }
    return flags;
}
#endif

#if BPE_UNIT_HOLDS(1)
uint32_t bpe_scan_ascii_lt_dispatch(const bpe_model_t *m, const uint8_t *p, int64_t n) {
    if (!m || m->added_mode != BPE_ADDED_MODE_OTHER_INLINE) {
        /* When called directly on a model with 0 added tokens in the Qwen2-only tests, keep '<' check only via
         * explicit bpe_scan_ascii_lt_scalar; inside encode_range, added_mode==NONE needs 0 triggers. */
#if BPE_HAVE_X86_AVX2_TARGET
        if (m && m->use_avx2 && n >= 32) return bpe_scan_ascii_0_avx2(p, n);
#endif
        return bpe_scan_ascii_0_scalar(p, n);
    }
#if BPE_HAVE_X86_AVX2_TARGET
    if (m->use_avx2 && n >= 32) {
        if (m->added_n_triggers == 1) return bpe_scan_ascii_1_avx2(p, n, m->added_trig[0]);
        if (m->added_n_triggers == 2) return bpe_scan_ascii_2_avx2(p, n, m->added_trig[0], m->added_trig[1]);
        if (m->added_n_triggers == 0) return bpe_scan_ascii_0_avx2(p, n);
    }
#endif
    return bpe_scan_ascii_triggers_scalar(m, p, n);
}
#endif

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

/* The rank of the pair (left, right) in the compact table, or INT32_MAX where the pair does not merge. */
static inline int32_t bpe_find_pair(const bpe_model_t *m, int32_t left, int32_t right) {
    uint64_t key = ((uint64_t)(uint32_t)left << BPE_PAIR_ID_BITS) | (uint32_t)right;
    uint64_t mask = m->merge_mask;
    const uint64_t *tbl = m->pairs;
    for (uint64_t h = bpe_mix64(key) & mask;; h = (h + 1) & mask) {
        uint64_t e = tbl[h];
        if ((e >> BPE_PAIR_ID_BITS) == key) return (int32_t)(e & BPE_PAIR_ID_MASK);
        if (e == UINT64_MAX) return INT32_MAX;
    }
}

/* The pair's merge in the model's table: 1 with its rank and merged id, or 0. */
static inline int bpe_pair_merge(const bpe_model_t *m, int32_t left, int32_t right, int32_t *rank, int32_t *merged) {
    if (m->pairs) {
        *rank = bpe_find_pair(m, left, right);
        if (*rank == INT32_MAX) return 0;
        *merged = m->pair_merged[*rank];
        return 1;
    }
    const bpe_merge_entry_t *e = bpe_find_merge(m, left, right);
    if (!e) return 0;
    *rank = e->rank;
    *merged = e->merged;
    return 1;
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
    int32_t rank, merged;
    if (bpe_pair_merge(m, left, right, &rank, &merged)) bpe_heap_push(q, qn, (bpe_queued_merge_t){rank, pos, merged});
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

#if BPE_UNITS != 0
BPE_CROSS_UNIT int bpe_merge_word_core(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *p,
                                       int64_t n, int32_t cap_toks[BPE_L1_TOK_MAX], int32_t *cap_ntok);
BPE_CROSS_UNIT int bpe_emit_long_word_cached(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink,
                                             const uint8_t *p, int64_t n, uint64_t h);
#endif

#if BPE_UNIT_HOLDS(9)
/* tokenizers' merge_all over the compact table for a word of at most BPE_SCAN_MERGE_MAX bytes, without the queue: each
 * adjacent pair's rank (INT32_MAX where none) in a row, and the lowest rank first, the leftmost of equals, until no pair
 * merges. The queue pops the same pair: lowest rank, then position, among the pairs the word holds now. Its entries go
 * stale only when a symbol of their pair has grown, and a grown pair spells a longer string, so it never makes the
 * entry's merged id again: the queue's check of the merged id keeps exactly the pairs the word still holds. */
static int bpe_merge_word_scan(
    const bpe_model_t *m,
    bpe_row_sink_t    *sink,
    const uint8_t     *p,
    int64_t            n,
    int32_t            cap_toks[BPE_L1_TOK_MAX],
    int32_t           *cap_ntok
) {
    int32_t id[BPE_SCAN_MERGE_MAX];
    int32_t rank[BPE_SCAN_MERGE_MAX];
    int32_t k = (int32_t)n;
    for (int32_t i = 0; i < k; i++) id[i] = m->byte_ids[p[i]];
    for (int32_t i = 0; i + 1 < k; i++) rank[i] = bpe_find_pair(m, id[i], id[i + 1]);
    for (;;) {
        int32_t at = -1, best = INT32_MAX;
        for (int32_t i = 0; i + 1 < k; i++) {
            if (rank[i] < best) {
                best = rank[i];
                at = i;
            }
        }
        if (at < 0) break;
        id[at] = m->pair_merged[best];
        for (int32_t i = at + 1; i + 1 < k; i++) id[i] = id[i + 1];
        for (int32_t i = at + 1; i + 2 < k; i++) rank[i] = rank[i + 1];
        k--;
        if (at > 0) rank[at - 1] = bpe_find_pair(m, id[at - 1], id[at]);
        if (at + 1 < k) rank[at] = bpe_find_pair(m, id[at], id[at + 1]);
    }
    if (k <= BPE_L1_TOK_MAX) {
        for (int32_t i = 0; i < k; i++) cap_toks[i] = id[i];
        *cap_ntok = k;
        return bpe_sink_push_small(sink, cap_toks, k);
    }
    for (int32_t i = 0; i < BPE_L1_TOK_MAX; i++) cap_toks[i] = id[i];
    *cap_ntok = BPE_L1_TOK_MAX + 1;
    for (int32_t i = 0; i < k; i++) {
        if (bpe_sink_push1(sink, id[i]) != 0) return -1;
    }
    return 0;
}

BPE_CROSS_UNIT int bpe_merge_word_core(
    const bpe_model_t *m,
    bpe_worker_t      *w,
    bpe_row_sink_t    *sink,
    const uint8_t     *p,
    int64_t            n,
    int32_t            cap_toks[BPE_L1_TOK_MAX],
    int32_t           *cap_ntok
) {
    if (m->pairs && n <= BPE_SCAN_MERGE_MAX) return bpe_merge_word_scan(m, sink, p, n, cap_toks, cap_ntok);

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
        int32_t rank, merged;
        if (!bpe_pair_merge(m, cur->id, right->id, &rank, &merged) || merged != top.merged) continue;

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
#endif

#if BPE_UNIT_HOLDS(9)
static inline int bpe_word_entry_holds(const bpe_word_entry_t *e, uint64_t h, const uint8_t *p, int64_t n) {
    return e->hash == h && e->len == (int32_t)n && memcmp((const uint8_t *)(e->ids + e->ntok), p, (size_t)n) == 0;
}

/* Room for one entry in the worker's arena, or NULL (the word then stays uncached). */
static void *bpe_word_arena_alloc(bpe_worker_t *w, size_t size) {
    size = (size + 7u) & ~(size_t)7u;
    bpe_word_arena_t *a = w->word_arena;
    if (!a || a->used + size > BPE_WORD_ARENA_BLOCK) {
        a = (bpe_word_arena_t *)malloc(sizeof(bpe_word_arena_t) + BPE_WORD_ARENA_BLOCK);
        if (!a) return NULL;
        a->next = w->word_arena;
        a->used = 0;
        w->word_arena = a;
    }
    void *at = a->data + a->used;
    a->used += size;
    return at;
}

static void bpe_word_cache_publish(
    bpe_worker_t *w, uint64_t h, const uint8_t *p, int64_t n, const int32_t *ids, int64_t ntok
) {
    bpe_word_entry_t *e = (bpe_word_entry_t *)bpe_word_arena_alloc(
        w, sizeof(bpe_word_entry_t) + (size_t)ntok * sizeof(int32_t) + (size_t)n);
    if (!e) return;
    e->hash = h;
    e->len  = (int32_t)n;
    e->ntok = (int32_t)ntok;
    memcpy(e->ids, ids, (size_t)ntok * sizeof(int32_t));
    memcpy((uint8_t *)(e->ids + ntok), p, (size_t)n);
    const bpe_word_cache_t *c = w->word_cache;
    uint64_t slot = h & c->mask;
    for (int probe = 0; probe < BPE_WORD_CACHE_PROBES; probe++, slot = (slot + 1) & c->mask) {
        bpe_word_entry_t *held = NULL;
        if (atomic_compare_exchange_strong_explicit(&c->slots[slot], &held, e, memory_order_release,
                                                    memory_order_acquire)) {
            return;
        }
        if (bpe_word_entry_holds(held, h, p, n)) return; /* another thread published this word first */
    }
}

/* A long word through the shared cache: its published ids, or its merge, published when the sink took every id. */
BPE_CROSS_UNIT int bpe_emit_long_word_cached(
    const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *p, int64_t n, uint64_t h
) {
    const bpe_word_cache_t *c = w->word_cache;
    uint64_t slot = h & c->mask;
    for (int probe = 0; probe < BPE_WORD_CACHE_PROBES; probe++, slot = (slot + 1) & c->mask) {
        const bpe_word_entry_t *e = atomic_load_explicit(&c->slots[slot], memory_order_acquire);
        if (!e) break;
        if (bpe_word_entry_holds(e, h, p, n)) {
            for (int32_t i = 0; i < e->ntok; i++) {
                if (bpe_sink_push1(sink, e->ids[i]) != 0) return -1;
            }
            return 0;
        }
    }
    int64_t written = sink->write_pos, uncut = sink->uncut_len;
    int32_t cap_toks[BPE_L1_TOK_MAX];
    int32_t cap_ntok = 0;
    if (bpe_merge_word_core(m, w, sink, p, n, cap_toks, &cap_ntok) != 0) return -1;
    int64_t ntok = sink->uncut_len - uncut;
    if (sink->write_pos - written == ntok && ntok <= BPE_WORD_MAX_TOKS) {
        bpe_word_cache_publish(w, h, p, n, sink->ids + written, ntok);
    }
    return 0;
}
#endif

static int bpe_is_self_token(
    const bpe_model_t *m, bpe_worker_t *w, const uint8_t *p, int64_t n, int32_t want_id
) {
    int32_t out_buf[2];
    bpe_row_sink_t sink = {
        .ids = out_buf, .ids_cap = 2,
        .row_start = 0, .write_pos = 0, .uncut_len = 0,
        .cap = 2, .has_cap = 1, .err = BPE_OK,
    };
    int32_t cap_toks[BPE_L1_TOK_MAX];
    int32_t cap_ntok = 0;
    int rc = bpe_merge_word_core(m, w, &sink, p, n, cap_toks, &cap_ntok);
    if (rc != 0) return sink.err;
    return (sink.uncut_len == 1 && out_buf[0] == want_id) ? 1 : 0;
}

/* ---- 3-tier emit_word hot path: 128 KiB L1 cache -> VocabSlot (is_self / ignore_merges) -> BPE ---- */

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
                    break;
                }
            }
        }

        int32_t cap_toks[BPE_L1_TOK_MAX];
        int32_t cap_ntok = 0;
        if (bpe_merge_word_core(m, w, sink, p, n, cap_toks, &cap_ntok) != 0) return -1;
        if (bpe_l1_can_pack(cap_ntok, cap_toks)) {
            l1->packed_key = key;
            l1->payload    = bpe_l1_pack((uint32_t)n, cap_ntok, cap_toks);
        }
        return 0;
    }

    uint64_t h = bpe_hash_bytes_long(p, n);
    if (n <= BPE_VOCAB_MAX_KEY_LEN && m->vocab != NULL) {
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

    if (w->word_cache != NULL && n <= BPE_WORD_MAX_LEN) {
        return bpe_emit_long_word_cached(m, w, sink, p, n, h);
    }
    int32_t cap_toks[BPE_L1_TOK_MAX];
    int32_t cap_ntok = 0;
    return bpe_merge_word_core(m, w, sink, p, n, cap_toks, &cap_ntok);
}

/* ---- Strict RFC 3629 UTF-8 decoder + 2-stage Unicode lookup ---- */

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
        if (__builtin_expect((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u), 0)) {
            return BPE_FB_INVALID_UTF8;
        }
        cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
             ((uint32_t)(b2 & 0x3Fu) << 6)  | (uint32_t)(b3 & 0x3Fu);
        len = 4;
    } else {
        return BPE_FB_INVALID_UTF8;
    }

    uint8_t entry = m->u16_stage2[((uint32_t)m->u16_stage1[cp >> BPE_U16_BLOCK_SHIFT] << BPE_U16_BLOCK_SHIFT) |
                                  (cp & (BPE_U16_BLOCK_SIZE - 1u))];
    if (__builtin_expect((entry & m->nfc_mask) != 0, 0)) return BPE_FB_NFC_UNSAFE;
    *step_out = len;
    *cls_out = entry & BPE_CLS_MASK;
    return BPE_FB_NONE;
}

/* ---- Added-token matching helpers (O(match_len) flat sorted-edge trie, exact LeftmostLongest) ---- */

static inline int64_t bpe_match_added_inline(
    const bpe_model_t *m, const uint8_t *p, int64_t rem, int32_t *out_id
) {
    uint32_t node = 0;
    int64_t best_len = 0;
    int32_t best_id = -1;
    const bpe_trie_node_t *nodes = m->trie_nodes;
    const bpe_trie_edge_t *edges = m->trie_edges;

    for (int64_t k = 0; k < rem; k++) {
        uint8_t ch = p[k];
        const bpe_trie_node_t *nd = &nodes[node];
        uint32_t cnt = nd->edge_count;
        if (cnt == 0) break;
        const bpe_trie_edge_t *e = edges + nd->edge_start;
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

/* ---- Contraction helpers: (?i:'s|'t|'re|'ve|'m|'ll|'d) including Unicode U+017F ('ſ' -> 's') ---- */

static inline int64_t bpe_match_contraction_ascii(const uint8_t *t, int64_t pos, int64_t n) {
    if (pos + 1 >= n || t[pos] != '\'') return 0;
    uint8_t d1 = t[pos + 1] | 0x20u;
    if (d1 == 's' || d1 == 't' || d1 == 'm' || d1 == 'd') return 2;
    if (pos + 2 < n) {
        uint8_t d2 = t[pos + 2] | 0x20u;
        if ((d1 == 'r' && d2 == 'e') || (d1 == 'v' && d2 == 'e') || (d1 == 'l' && d2 == 'l')) return 3;
    }
    return 0;
}

static inline int64_t bpe_match_contraction_uni(const uint8_t *t, int64_t pos, int64_t n) {
    if (pos + 1 >= n || t[pos] != '\'') return 0;
    uint8_t b1 = t[pos + 1];
    if (b1 < 0x80u) {
        uint8_t d1 = b1 | 0x20u;
        if (d1 == 's' || d1 == 't' || d1 == 'm' || d1 == 'd') return 2;
        if (pos + 2 < n && t[pos + 2] < 0x80u) {
            uint8_t d2 = t[pos + 2] | 0x20u;
            if ((d1 == 'r' && d2 == 'e') || (d1 == 'v' && d2 == 'e') || (d1 == 'l' && d2 == 'l')) return 3;
        }
        return 0;
    }
    /* U+017F (LATIN SMALL LETTER LONG S, UTF-8 0xC5 0xBF): sole non-ASCII code point in Unicode 16.0
     * that case-folds to any contraction suffix in Oniguruma 6.9.10; NFC-safe. */
    if (pos + 2 < n && b1 == 0xC5u && t[pos + 2] == 0xBFu) return 3;
    return 0;
}

#if BPE_FAMILY_QWEN2
/* ============================================================================================
 * PATTERN 0: QWEN2 LEXERS (pure-ASCII fast path + full Unicode 16.0 + inline added-token trie)
 * ============================================================================================ */

/* The end of the Qwen2 regex's match at t[i] (a byte that is not BPE_CUT_STOP) by its ASCII branches over ``cls`` (one of
 * the model's ascii_cut_class), or -1 where the cut would read a BPE_CUT_STOP byte: the next byte, or the byte that ends a
 * run. Every byte it reads before that is ASCII and starts no added token, so the Unicode lexer reads the same bytes, with
 * the same classes, down the same branch: it cuts the word the same way. */
static inline int64_t bpe_qwen2_ascii_word_end(const uint8_t *cls, const uint8_t *t, int64_t i, int64_t n) {
    uint8_t c = t[i];
    uint8_t k = cls[c];
    int64_t j;

    if (i + 1 < n && cls[t[i + 1]] == BPE_CUT_STOP) return -1;
    if (c == '\'') {
        if (i + 2 < n && cls[t[i + 2]] == BPE_CUT_STOP) return -1;
        int64_t clen = bpe_match_contraction_ascii(t, i, n);
        if (clen > 0) return i + clen;
    }

    if (k == BPE_CLS_LETTER) {
        j = bpe_ascii_letter_run_end(t, i + 1, n, 0x20, 'a');
    } else if ((k == BPE_CLS_SPACE || k == BPE_CLS_OTHER) && i + 1 < n && cls[t[i + 1]] == BPE_CLS_LETTER) {
        j = bpe_ascii_letter_run_end(t, i + 2, n, 0x20, 'a');
    } else if (k == BPE_CLS_NUMBER) {
        return i + 1;
    } else if (k == BPE_CLS_OTHER || (c == ' ' && i + 1 < n && cls[t[i + 1]] == BPE_CLS_OTHER)) {
        j = (k == BPE_CLS_OTHER) ? i + 1 : i + 2;
        while (j < n && cls[t[j]] == BPE_CLS_OTHER) j++;
        while (j < n && cls[t[j]] == BPE_CLS_NEWLINE) j++;
    } else {
        int64_t last_nl_end = -1;
        j = i;
        while (j < n) {
            uint8_t kj = cls[t[j]];
            if (kj == BPE_CLS_NEWLINE) {
                j++;
                last_nl_end = j;
            } else if (kj == BPE_CLS_SPACE) {
                j++;
            } else {
                break;
            }
        }
        if (j < n && cls[t[j]] == BPE_CUT_STOP) return -1;
        if (last_nl_end != -1) return last_nl_end;
        return (j < n && j - 1 > i) ? j - 1 : j;
    }
    return (j < n && cls[t[j]] == BPE_CUT_STOP) ? -1 : j;
}

#if BPE_UNIT_HOLDS(3)
BPE_CROSS_UNIT int bpe_lex_qwen2_ascii_plain(
    const bpe_model_t *m,
    bpe_worker_t      *w,
    bpe_row_sink_t    *sink,
    const uint8_t     *t,
    int64_t            n,
    uint8_t           *fb_reason
) {
    const uint8_t *cls = m->ascii_cut_class[0];
    const uint8_t *row_end = t + n;

    /* An ASCII row holds no BPE_CUT_STOP byte of cls, so every cut ends a word. */
    for (int64_t i = 0; i < n;) {
        int64_t j = bpe_qwen2_ascii_word_end(cls, t, i, n);
        if (__builtin_expect(j - i > BPE_MAX_WORD_BYTES, 0)) {
            *fb_reason = BPE_FB_WORD_TOO_LONG;
            return 1;
        }
        if (bpe_emit_word(m, w, sink, t + i, j - i, row_end) != 0) return -1;
        i = j;
    }
    return 0;
}
#endif

#if BPE_UNIT_HOLDS(4)
BPE_CROSS_UNIT int bpe_lex_qwen2_unicode(
    const bpe_model_t       *m,
    bpe_worker_t            *w,
    bpe_row_sink_t          *sink,
    const uint8_t           *t,
    int64_t                  n,
    const bpe_encode_opts_t *opts,
    int                      check_added,
    uint8_t                 *fb_reason
) {
    const uint8_t *row_end = t + n;
    const uint8_t *cls = m->ascii_cut_class[check_added ? 1 : 0];

    for (int64_t i = 0; i < n;) {
        /* A word on ASCII text is cut by the ASCII branches; one that reaches a byte past ASCII or a possible added token is
         * cut below, from the same place. */
        if (cls[t[i]] != BPE_CUT_STOP) {
            int64_t j = bpe_qwen2_ascii_word_end(cls, t, i, n);
            if (j >= 0) {
                if (__builtin_expect(j - i > BPE_MAX_WORD_BYTES, 0)) {
                    *fb_reason = BPE_FB_WORD_TOO_LONG;
                    return 1;
                }
                if (bpe_emit_word(m, w, sink, t + i, j - i, row_end) != 0) return -1;
                i = j;
                continue;
            }
        }
        int64_t word_end = i;
        int64_t next_i = i;
        int32_t trailing_added_id = -1;

        /* Place 1: added token at current position. */
        if (__builtin_expect(check_added && m->added_first[t[i]], 0)) {
            int32_t added_id = 0;
            int64_t mlen = bpe_match_added_inline(m, t + i, n - i, &added_id);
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
        if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }

        /* Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) including U+017F. */
        if (t[i] == '\'') {
            int64_t clen = bpe_match_contraction_uni(t, i, n);
            if (clen > 0) {
                word_end = next_i = i + clen;
                goto emit_uni;
            }
        }

        /* Alt 3: \p{N}. */
        if (k0 == BPE_CLS_NUMBER) {
            word_end = next_i = i + step0;
            goto emit_uni;
        }

        /* Alt 2a: \p{L}+. */
        if (k0 == BPE_CLS_LETTER) {
            int64_t j = i + step0;
            while (j < n) {
                int64_t step = 0;
                uint8_t kj = 0;
                err = bpe_decode_utf8_cls(m, t, j, n, &step, &kj);
                if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }
                if (kj != BPE_CLS_LETTER) break;
                j += step;
            }
            word_end = next_i = j;
            goto emit_uni;
        }

        if (k0 == BPE_CLS_SPACE || k0 == BPE_CLS_OTHER) {
            int64_t p1 = i + step0;
            if (p1 < n) {
                /* Place 2a: added token after single SPACE or OTHER char. */
                if (__builtin_expect(check_added && m->added_first[t[p1]], 0)) {
                    int32_t added_id = 0;
                    int64_t mlen = bpe_match_added_inline(m, t + p1, n - p1, &added_id);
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
                if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }

                /* Alt 2b: [^\r\n\p{L}\p{N}]\p{L}+. */
                if (k1 == BPE_CLS_LETTER) {
                    int64_t j = p1 + step1;
                    while (j < n) {
                        int64_t step = 0;
                        uint8_t kj = 0;
                        err = bpe_decode_utf8_cls(m, t, j, n, &step, &kj);
                        if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }
                        if (kj != BPE_CLS_LETTER) break;
                        j += step;
                    }
                    word_end = next_i = j;
                    goto emit_uni;
                }

                /* Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]*. */
                if (k0 == BPE_CLS_OTHER || (t[i] == ' ' && k1 == BPE_CLS_OTHER)) {
                    int64_t j = (k1 == BPE_CLS_OTHER) ? (p1 + step1) : p1;
                    int64_t pending_added_len = 0;
                    while (j < n) {
                        /* Place 2b: added token inside CLS_OTHER+ run. */
                        if (__builtin_expect(check_added && m->added_first[t[j]], 0)) {
                            int32_t added_id = 0;
                            int64_t mlen = bpe_match_added_inline(m, t + j, n - j, &added_id);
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
                        if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }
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
                word_end = next_i = p1;
                goto emit_uni;
            }
        }

        /* Alt 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+. */
        {
            int64_t last_nl_end = (k0 == BPE_CLS_NEWLINE) ? (i + step0) : -1;
            int64_t last_char_start = i;
            int64_t j = i + step0;
            int32_t ws_added_id = -1;
            int64_t ws_added_len = 0;
            while (j < n) {
                /* Place 3: added token immediately after \s run. */
                if (__builtin_expect(check_added && m->added_first[t[j]], 0)) {
                    int32_t added_id = 0;
                    int64_t mlen = bpe_match_added_inline(m, t + j, n - j, &added_id);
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
                if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }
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
                word_end = next_i = last_nl_end;
            } else if (ws_added_len > 0) {
                word_end = j;
                trailing_added_id = ws_added_id;
                next_i = j + ws_added_len;
            } else {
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
#endif
#endif

#if BPE_FAMILY_CASED
/* ============================================================================================
 * PATTERNS 1 & 2: O200K & TEKKEN LEXERS (constant-folded is_o200k = 1 / 0)
 *
 * O200K:  [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *        |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *        |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * Tekken: identical except no contraction suffix and single \p{N}.
 * ============================================================================================ */

/* Pure-ASCII fast path: on ASCII, U={UPPER} and W={LOWER} are disjoint (no CASELESS/MARK), so
 * (P? U* W+ C?) | (P? U+ W* C?) collapses provably to P? UPPER* LOWER* (non-empty) C?. */
/* The end of the o200k (``is_o200k``) or Tekken regex's match at t[i] (a byte that is not BPE_CUT_STOP) by its ASCII
 * branches over ``cls`` (one of the model's ascii_cut_class), or -1 where the cut would read a BPE_CUT_STOP byte: the next
 * byte, the byte that ends a run, or a byte of a contraction after a letter run. Every byte it reads before that is ASCII
 * and starts no added token, so the Unicode lexer reads the same bytes, with the same classes, down the same branch. */
static inline int64_t bpe_cased_ascii_word_end(const uint8_t *cls, const uint8_t *t, int64_t i, int64_t n, int is_o200k) {
    uint8_t c = t[i];
    uint8_t k = cls[c];
    int64_t j;

    if (i + 1 < n && cls[t[i + 1]] == BPE_CUT_STOP) return -1;
    if (k == BPE_O_UPPER || k == BPE_O_LOWER ||
        ((k == BPE_O_SPACE || k == BPE_O_OTHER) && i + 1 < n &&
         (cls[t[i + 1]] == BPE_O_UPPER || cls[t[i + 1]] == BPE_O_LOWER))) {
        /* Alt 1 & Alt 2 on ASCII: UPPER/LOWER start, or SPACE/OTHER prefix + UPPER/LOWER, then the contraction. */
        j = (k == BPE_O_UPPER || k == BPE_O_LOWER) ? i : i + 1;
        while (j < n && cls[t[j]] == BPE_O_UPPER) j++;
        j = bpe_ascii_letter_run_end(t, j, n, 0, 'a');
        if (j < n && cls[t[j]] == BPE_CUT_STOP) return -1;
        if (is_o200k && j < n && t[j] == '\'') {
            if ((j + 1 < n && cls[t[j + 1]] == BPE_CUT_STOP) || (j + 2 < n && cls[t[j + 2]] == BPE_CUT_STOP)) return -1;
            j += bpe_match_contraction_ascii(t, j, n);
        }
        return j;
    }
    if (k == BPE_O_NUMBER) {
        /* Alt 3: \p{N}{1,3} (O200K) or \p{N} (Tekken). */
        j = i + 1;
        if (is_o200k && j < n && cls[t[j]] == BPE_O_NUMBER) {
            j++;
            if (j < n && cls[t[j]] == BPE_CUT_STOP) return -1;
            if (j < n && cls[t[j]] == BPE_O_NUMBER) j++;
        }
        return j;
    }
    if (k == BPE_O_OTHER || (c == ' ' && i + 1 < n && cls[t[i + 1]] == BPE_O_OTHER)) {
        /* Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*. */
        j = (k == BPE_O_OTHER) ? i + 1 : i + 2;
        while (j < n && cls[t[j]] == BPE_O_OTHER) j++;
        while (j < n && (cls[t[j]] == BPE_O_NEWLINE || t[j] == '/')) j++;
        return (j < n && cls[t[j]] == BPE_CUT_STOP) ? -1 : j;
    }
    /* Alt 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+. */
    int64_t last_nl_end = -1;
    j = i;
    while (j < n) {
        uint8_t kj = cls[t[j]];
        if (kj == BPE_O_NEWLINE) {
            j++;
            last_nl_end = j;
        } else if (kj == BPE_O_SPACE) {
            j++;
        } else {
            break;
        }
    }
    if (j < n && cls[t[j]] == BPE_CUT_STOP) return -1;
    if (last_nl_end != -1) return last_nl_end;
    return (j < n && j - 1 > i) ? j - 1 : j;
}

static inline int bpe_lex_o200k_ascii_impl(
    const bpe_model_t *m,
    bpe_worker_t      *w,
    bpe_row_sink_t    *sink,
    const uint8_t     *t,
    int64_t            n,
    int                is_o200k,
    uint8_t           *fb_reason
) {
    const uint8_t *cls = m->ascii_cut_class[0];
    const uint8_t *row_end = t + n;

    /* An ASCII row holds no BPE_CUT_STOP byte of cls, so every cut ends a word. */
    for (int64_t i = 0; i < n;) {
        int64_t j = bpe_cased_ascii_word_end(cls, t, i, n, is_o200k);
        if (__builtin_expect(j - i > BPE_MAX_WORD_BYTES, 0)) {
            *fb_reason = BPE_FB_WORD_TOO_LONG;
            return 1;
        }
        if (bpe_emit_word(m, w, sink, t + i, j - i, row_end) != 0) return -1;
        i = j;
    }
    return 0;
}

/* Closed-form O(len) single-pass match of Oniguruma's (U* W+ C?) [and (U+ W* C?) when allow_alt2]
 * starting at `start` (without P). Exhaustively verified against direct backtracking on 738,992
 * sequences covering all 8 classes, contraction suffixes, U+017F, and \p{M} overlap.
 * Returns: 1 on match (*end_out set), 0 on no match, -1 on UTF-8/NFC fallback (*fb_err set). */
static inline int bpe_o200k_match_uw(
    const bpe_model_t *m,
    const uint8_t     *t,
    int64_t            start,
    int64_t            n,
    int                allow_alt2,
    int                is_o200k,
    int64_t           *end_out,
    uint8_t           *fb_err
) {
    int64_t j = start;
    int64_t last_uw_end = -1;
    int64_t step = 0;
    uint8_t kj = 0;
    int have_peek = 0;

    while (j < n) {
        uint8_t err = bpe_decode_utf8_cls(m, t, j, n, &step, &kj);
        if (__builtin_expect(err != BPE_FB_NONE, 0)) {
            *fb_err = err;
            return -1;
        }
        if (kj == BPE_O_UPPER) {
            j += step;
        } else if (kj == BPE_O_CASELESS || kj == BPE_O_MARK) {
            j += step;
            last_uw_end = j;
        } else {
            have_peek = 1;
            break;
        }
    }

    /* Case 1: U* followed by LOWER -> Alt 1 succeeds with greedy W+. */
    if (have_peek && kj == BPE_O_LOWER) {
        j += step;
        while (j < n) {
            uint8_t err = bpe_decode_utf8_cls(m, t, j, n, &step, &kj);
            if (__builtin_expect(err != BPE_FB_NONE, 0)) {
                *fb_err = err;
                return -1;
            }
            if (kj != BPE_O_LOWER && kj != BPE_O_CASELESS && kj != BPE_O_MARK) break;
            j += step;
        }
        if (is_o200k) j += bpe_match_contraction_uni(t, j, n);
        *end_out = j;
        return 1;
    }

    /* Case 2: U* contained >= 1 char in U ∩ W = {CASELESS, MARK} -> Alt 1 backtracks to last_uw_end. */
    if (last_uw_end != -1) {
        if (is_o200k) last_uw_end += bpe_match_contraction_uni(t, last_uw_end, n);
        *end_out = last_uw_end;
        return 1;
    }

    /* Case 3: Alt 1 failed (pure UPPER run with no LOWER after); try Alt 2 (U+ W* C?) if allowed. */
    if (allow_alt2 && j > start) {
        if (is_o200k) j += bpe_match_contraction_uni(t, j, n);
        *end_out = j;
        return 1;
    }
    return 0;
}

static inline int bpe_lex_o200k_unicode_impl(
    const bpe_model_t       *m,
    bpe_worker_t            *w,
    bpe_row_sink_t          *sink,
    const uint8_t           *t,
    int64_t                  n,
    const bpe_encode_opts_t *opts,
    int                      check_added,
    int                      is_o200k,
    uint8_t                 *fb_reason
) {
    const uint8_t *row_end = t + n;
    const uint8_t *cls = m->ascii_cut_class[check_added ? 1 : 0];

    for (int64_t i = 0; i < n;) {
        /* A word on ASCII text is cut by the ASCII branches; one that reaches a byte past ASCII or a possible added token is
         * cut below, from the same place. */
        if (cls[t[i]] != BPE_CUT_STOP) {
            int64_t j = bpe_cased_ascii_word_end(cls, t, i, n, is_o200k);
            if (j >= 0) {
                if (__builtin_expect(j - i > BPE_MAX_WORD_BYTES, 0)) {
                    *fb_reason = BPE_FB_WORD_TOO_LONG;
                    return 1;
                }
                if (bpe_emit_word(m, w, sink, t + i, j - i, row_end) != 0) return -1;
                i = j;
                continue;
            }
        }
        int64_t word_end = i;
        int64_t next_i = i;
        int32_t trailing_added_id = -1;

        /* Place 1: added token at current position. */
        if (__builtin_expect(check_added && m->added_first[t[i]], 0)) {
            int32_t added_id = 0;
            int64_t mlen = bpe_match_added_inline(m, t + i, n - i, &added_id);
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
        if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }

        /* Alt 3: \p{N}{1,3} (O200K) or \p{N} (Tekken). */
        if (k0 == BPE_O_NUMBER) {
            int64_t j = i + step0;
            if (is_o200k) {
                for (int cnt = 1; cnt < 3 && j < n; cnt++) {
                    int64_t step = 0;
                    uint8_t kj = 0;
                    err = bpe_decode_utf8_cls(m, t, j, n, &step, &kj);
                    if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }
                    if (kj != BPE_O_NUMBER) break;
                    j += step;
                }
            }
            word_end = next_i = j;
            goto emit_o_uni;
        }

        /* Alt 1 / Alt 2 starting directly with UPPER, LOWER, or CASELESS (not in P). */
        if (k0 == BPE_O_UPPER || k0 == BPE_O_LOWER || k0 == BPE_O_CASELESS) {
            int64_t end_pos = 0;
            int mrc = bpe_o200k_match_uw(m, t, i, n, 1, is_o200k, &end_pos, &err);
            if (__builtin_expect(mrc < 0, 0)) { *fb_reason = err; return 1; }
            word_end = next_i = end_pos;
            goto emit_o_uni;
        }

        /* MARK (\p{M}) is in BOTH P=[^\r\n\p{L}\p{N}] and U ∩ W:
         * Alt 1 greedily tries P=t[i] + U*W+C? at p1; if that fails, backtracks P to empty and
         * matches W+=t[i] + C? (so Alt 1 ALWAYS succeeds when k0 == MARK). */
        if (k0 == BPE_O_MARK) {
            int64_t p1 = i + step0;
            if (p1 < n) {
                /* Place 2a: added token immediately after MARK -> hard segment boundary. */
                if (__builtin_expect(check_added && m->added_first[t[p1]], 0)) {
                    int32_t added_id = 0;
                    int64_t mlen = bpe_match_added_inline(m, t + p1, n - p1, &added_id);
                    if (mlen > 0) {
                        if (__builtin_expect(opts->encode_special_tokens != 0, 0)) {
                            *fb_reason = BPE_FB_ADDED_TOKEN;
                            return 1;
                        }
                        word_end = p1;
                        trailing_added_id = added_id;
                        next_i = p1 + mlen;
                        goto emit_o_uni;
                    }
                }
                int64_t end_pos = 0;
                int mrc = bpe_o200k_match_uw(m, t, p1, n, 0, is_o200k, &end_pos, &err);
                if (__builtin_expect(mrc < 0, 0)) { *fb_reason = err; return 1; }
                if (mrc > 0) {
                    word_end = next_i = end_pos;
                    goto emit_o_uni;
                }
            }
            word_end = p1 + (is_o200k ? bpe_match_contraction_uni(t, p1, n) : 0);
            next_i = word_end;
            goto emit_o_uni;
        }

        /* k0 is BPE_O_SPACE or BPE_O_OTHER (in P, not in U ∪ W). */
        if (k0 == BPE_O_SPACE || k0 == BPE_O_OTHER) {
            int64_t p1 = i + step0;
            if (p1 < n) {
                /* Place 2a: added token immediately after single SPACE or OTHER char. */
                if (__builtin_expect(check_added && m->added_first[t[p1]], 0)) {
                    int32_t added_id = 0;
                    int64_t mlen = bpe_match_added_inline(m, t + p1, n - p1, &added_id);
                    if (mlen > 0) {
                        if (__builtin_expect(opts->encode_special_tokens != 0, 0)) {
                            *fb_reason = BPE_FB_ADDED_TOKEN;
                            return 1;
                        }
                        word_end = p1;
                        trailing_added_id = added_id;
                        next_i = p1 + mlen;
                        goto emit_o_uni;
                    }
                }

                /* Try Alt 1 / Alt 2 with P = t[i..p1) + body at p1. */
                int64_t end_pos = 0;
                int mrc = bpe_o200k_match_uw(m, t, p1, n, 1, is_o200k, &end_pos, &err);
                if (__builtin_expect(mrc < 0, 0)) { *fb_reason = err; return 1; }
                if (mrc > 0) {
                    word_end = next_i = end_pos;
                    goto emit_o_uni;
                }

                /* Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*.
                 * Note: [^\s\p{L}\p{N}] == {BPE_O_OTHER, BPE_O_MARK}. When t[i]==' ', k1 cannot be
                 * MARK here because Alt 1 above already matched ' ' + MARK. Inside the '+' run,
                 * however, MARK can appear after OTHER (e.g. "!!\uFE0F" or ZWJ emoji + VS16). */
                int64_t step1 = 0;
                uint8_t k1 = 0;
                err = bpe_decode_utf8_cls(m, t, p1, n, &step1, &k1);
                if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }

                if (k0 == BPE_O_OTHER || (t[i] == ' ' && k1 == BPE_O_OTHER)) {
                    int64_t j = (k1 == BPE_O_OTHER || k1 == BPE_O_MARK) ? (p1 + step1) : p1;
                    int64_t pending_added_len = 0;
                    while (j < n) {
                        /* Place 2b: added token inside [^\s\p{L}\p{N}]+ run (stops before [\r\n/]*). */
                        if (__builtin_expect(check_added && m->added_first[t[j]], 0)) {
                            int32_t added_id = 0;
                            int64_t mlen = bpe_match_added_inline(m, t + j, n - j, &added_id);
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
                        if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }
                        if (kj != BPE_O_OTHER && kj != BPE_O_MARK) break;
                        j += step;
                    }
                    if (pending_added_len == 0) {
                        /* Inline added tokens never start with '\r', '\n', or '/'. */
                        while (j < n && (t[j] == '\r' || t[j] == '\n' || t[j] == '/')) j++;
                    }
                    word_end = j;
                    next_i = j + pending_added_len;
                    goto emit_o_uni;
                }
            } else if (k0 == BPE_O_OTHER) {
                word_end = next_i = p1;
                goto emit_o_uni;
            }
        }

        /* Alt 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+. */
        {
            int64_t last_nl_end = (k0 == BPE_O_NEWLINE) ? (i + step0) : -1;
            int64_t last_char_start = i;
            int64_t j = i + step0;
            int32_t ws_added_id = -1;
            int64_t ws_added_len = 0;
            while (j < n) {
                /* Place 3: added token immediately after \s run. */
                if (__builtin_expect(check_added && m->added_first[t[j]], 0)) {
                    int32_t added_id = 0;
                    int64_t mlen = bpe_match_added_inline(m, t + j, n - j, &added_id);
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
                if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb_reason = err; return 1; }
                if (kj == BPE_O_NEWLINE) {
                    last_char_start = j;
                    j += step;
                    last_nl_end = j;
                } else if (kj == BPE_O_SPACE) {
                    last_char_start = j;
                    j += step;
                } else {
                    break;
                }
            }
            if (last_nl_end != -1) {
                word_end = next_i = last_nl_end;
            } else if (ws_added_len > 0) {
                word_end = j;
                trailing_added_id = ws_added_id;
                next_i = j + ws_added_len;
            } else {
                if (j < n && last_char_start > i) j = last_char_start;
                word_end = next_i = j;
            }
        }

    emit_o_uni:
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

#if BPE_UNIT_HOLDS(5)
BPE_CROSS_UNIT int bpe_lex_o200k_ascii_plain(
    const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink,
    const uint8_t *t, int64_t n, uint8_t *fb_reason
) {
    return bpe_lex_o200k_ascii_impl(m, w, sink, t, n, 1, fb_reason);
}
#endif

#if BPE_UNIT_HOLDS(5)
BPE_CROSS_UNIT int bpe_lex_tekken_ascii_plain(
    const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink,
    const uint8_t *t, int64_t n, uint8_t *fb_reason
) {
    return bpe_lex_o200k_ascii_impl(m, w, sink, t, n, 0, fb_reason);
}
#endif

#if BPE_UNIT_HOLDS(6)
BPE_CROSS_UNIT int bpe_lex_o200k_unicode(
    const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink,
    const uint8_t *t, int64_t n, const bpe_encode_opts_t *opts, int check_added, uint8_t *fb_reason
) {
    return bpe_lex_o200k_unicode_impl(m, w, sink, t, n, opts, check_added, 1, fb_reason);
}
#endif

#if BPE_UNIT_HOLDS(7)
BPE_CROSS_UNIT int bpe_lex_tekken_unicode(
    const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink,
    const uint8_t *t, int64_t n, const bpe_encode_opts_t *opts, int check_added, uint8_t *fb_reason
) {
    return bpe_lex_o200k_unicode_impl(m, w, sink, t, n, opts, check_added, 0, fb_reason);
}
#endif
#endif

#if BPE_UNITS != 0
#if BPE_FAMILY_QWEN2
BPE_CROSS_UNIT int bpe_lex_qwen2_ascii_plain(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *t,
                                        int64_t n, uint8_t *fb_reason);
BPE_CROSS_UNIT int bpe_lex_qwen2_unicode(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *t,
                                    int64_t n, const bpe_encode_opts_t *opts, int check_added, uint8_t *fb_reason);
#endif
#if BPE_FAMILY_CASED
BPE_CROSS_UNIT int bpe_lex_o200k_ascii_plain(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *t,
                                        int64_t n, uint8_t *fb_reason);
BPE_CROSS_UNIT int bpe_lex_tekken_ascii_plain(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *t,
                                         int64_t n, uint8_t *fb_reason);
BPE_CROSS_UNIT int bpe_lex_o200k_unicode(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *t,
                                    int64_t n, const bpe_encode_opts_t *opts, int check_added, uint8_t *fb_reason);
BPE_CROSS_UNIT int bpe_lex_tekken_unicode(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *t,
                                     int64_t n, const bpe_encode_opts_t *opts, int check_added, uint8_t *fb_reason);
#endif
#endif

#if BPE_UNIT_HOLDS(1)
/* Whether the MAYBE code point cp (class rank `rank`), not blocked from `starter`, may compose with it (UAX #15
 * section 10): a primary composite's pair, Hangul's L + V or LV + T, or a starter whose decomposition holds a
 * non-starter of a higher class, which canonical ordering would move behind cp. */
static int bpe_nfc_composes(const bpe_model_t *m, uint32_t starter, uint32_t cp, uint8_t rank) {
    if (starter >= 0x1100u && starter <= 0x1112u && cp >= 0x1161u && cp <= 0x1175u) return 1;
    if (starter >= 0xAC00u && starter <= 0xD7A3u && (starter - 0xAC00u) % 28u == 0 && cp >= 0x11A8u && cp <= 0x11C2u)
        return 1;
    uint64_t key = ((uint64_t)starter << 21) | cp;
    uint32_t lo = 0, hi = m->nfc_n_pairs;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (m->nfc_pairs[mid] < key) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < m->nfc_n_pairs && m->nfc_pairs[lo] == key) return 1;
    lo = 0;
    hi = m->nfc_n_starters;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if ((m->nfc_starters[mid] >> 8) < starter) lo = mid + 1u;
        else hi = mid;
    }
    return lo < m->nfc_n_starters && (m->nfc_starters[lo] >> 8) == starter && (m->nfc_starters[lo] & 0xFFu) > rank;
}

/* ---- NFC check (UAX #15 sections 9 and 10) over the model's table ----
 * 1 when no code point of the row has BPE_NFC_CHECK_FAIL, the combining classes of its non-starters never decrease
 * between two starters, and no BPE_NFC_CHECK_MAYBE code point composes with the last starter before it (it is blocked
 * from it, or bpe_nfc_composes says no): the row is NFC under Unicode 16.0.0, and so under every version (the
 * normalization stability policy; a version that knows fewer code points reorders and composes less). 0 otherwise, or
 * on invalid UTF-8. */
static int bpe_row_is_nfc(const bpe_model_t *m, const uint8_t *t, int64_t n) {
    uint8_t last = 0;              /* the class rank of the code point before */
    uint32_t starter = UINT32_MAX; /* the last starter, none yet */
    int32_t between = -1;          /* the highest rank among the non-starters since that starter, -1: none */
    for (int64_t i = 0; i < n;) {
        uint8_t b0 = t[i];
        if (b0 < 0x80u) {
            last = 0;
            starter = b0;
            between = -1;
            i++;
            continue;
        }
        uint32_t cp;
        int64_t len;
        if (b0 >= 0xC2u && b0 <= 0xDFu && i + 2 <= n && (t[i + 1] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(t[i + 1] & 0x3Fu);
            len = 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu && i + 3 <= n && (t[i + 1] & 0xC0u) == 0x80u &&
                   (t[i + 2] & 0xC0u) == 0x80u && !(b0 == 0xE0u && t[i + 1] < 0xA0u) &&
                   !(b0 == 0xEDu && t[i + 1] >= 0xA0u)) {
            cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(t[i + 1] & 0x3Fu) << 6) | (uint32_t)(t[i + 2] & 0x3Fu);
            len = 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u && i + 4 <= n && (t[i + 1] & 0xC0u) == 0x80u &&
                   (t[i + 2] & 0xC0u) == 0x80u && (t[i + 3] & 0xC0u) == 0x80u && !(b0 == 0xF0u && t[i + 1] < 0x90u) &&
                   !(b0 == 0xF4u && t[i + 1] >= 0x90u)) {
            cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(t[i + 1] & 0x3Fu) << 12) |
                 ((uint32_t)(t[i + 2] & 0x3Fu) << 6) | (uint32_t)(t[i + 3] & 0x3Fu);
            len = 4;
        } else {
            return 0;
        }
        uint8_t entry = m->nfc_stage2[(size_t)m->nfc_stage1[cp >> 8] * 256u + (cp & 0xFFu)];
        if (entry & BPE_NFC_CHECK_FAIL) return 0;
        uint8_t rank = (uint8_t)(entry & BPE_NFC_CHECK_CLASS);
        if (rank != 0 && last > rank) return 0;
        if ((entry & BPE_NFC_CHECK_MAYBE) && starter != UINT32_MAX) {
            int blocked = rank != 0 ? between >= (int32_t)rank : between != -1;
            if (!blocked && bpe_nfc_composes(m, starter, cp, rank)) return 0;
        }
        last = rank;
        if (rank == 0) {
            starter = cp;
            between = -1;
        } else if ((int32_t)rank > between) {
            between = rank;
        }
        i += len;
    }
    return 1;
}

/* One row through the lexer of the model's pattern; rc as the lexers return it. */
static int bpe_lex_row(
    const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *ptr, int64_t len,
    const bpe_encode_opts_t *opts, int plain_ascii, int check_added, uint8_t *fb_reason
) {
    int rc = -1; /* unreachable: bpe_model_create_ex refuses a pattern this build left out */
#if BPE_FAMILY_QWEN2
    if (m->pattern == BPE_PATTERN_QWEN2) {
        rc = plain_ascii ? bpe_lex_qwen2_ascii_plain(m, w, sink, ptr, len, fb_reason)
                         : bpe_lex_qwen2_unicode(m, w, sink, ptr, len, opts, check_added, fb_reason);
    }
#endif
#if BPE_FAMILY_CASED
    if (m->pattern == BPE_PATTERN_O200K) {
        rc = plain_ascii ? bpe_lex_o200k_ascii_plain(m, w, sink, ptr, len, fb_reason)
                         : bpe_lex_o200k_unicode(m, w, sink, ptr, len, opts, check_added, fb_reason);
    } else if (m->pattern == BPE_PATTERN_TEKKEN) {
        rc = plain_ascii ? bpe_lex_tekken_ascii_plain(m, w, sink, ptr, len, fb_reason)
                         : bpe_lex_tekken_unicode(m, w, sink, ptr, len, opts, check_added, fb_reason);
    }
#endif
    return rc;
}

/* ---- Single-thread range encoder ---- */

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

    int64_t safe_ids_cap = out->ids_cap < (int64_t)INT32_MAX ? out->ids_cap : (int64_t)INT32_MAX;

    /* Rows NFC-normalized already need no NFC_UNSAFE check: they are lexed with a copy of the model whose mask is off
     * (the copy shares every table). */
    bpe_model_t nfc_free = *m;
    nfc_free.nfc_mask    = 0u;
    if (opts->text_is_nfc && m->nfc_mask) m = &nfc_free;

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
        int check_added = (m->added_mode == BPE_ADDED_MODE_OTHER_INLINE) &&
                          ((scan_flags & BPE_SCAN_HAS_TRIGGER) != 0);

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
        int plain_ascii = ((scan_flags & BPE_SCAN_NON_ASCII) == 0) && !check_added;
        int rc = bpe_lex_row(m, w, &sink, ptr, len, opts, plain_ascii, check_added, &fb_reason);
        /* A row left for a code point NFC may change, which the quick check proves NFC: NFC leaves it as it is, so it is
         * lexed again as it is, from its first id. */
        if (__builtin_expect(rc > 0 && fb_reason == BPE_FB_NFC_UNSAFE && m->nfc_stage1 != NULL, 0) &&
            bpe_row_is_nfc(m, ptr, len)) {
            sink.write_pos = sink.row_start;
            sink.uncut_len = 0;
            sink.err       = BPE_OK;
            fb_reason      = BPE_FB_NONE;
            rc = bpe_lex_row(&nfc_free, w, &sink, ptr, len, opts, plain_ascii, check_added, &fb_reason);
        }

        if (__builtin_expect(rc < 0, 0)) {
            out->status = sink.err ? sink.err : BPE_ERR_NOMEM;
            return out->status;
        }

        if (__builtin_expect(rc > 0, 0)) {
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

/* ---- Multi-thread chunk dispatcher ---- */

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

/* Points the call's workers at a fresh, empty long-word cache; where its table cannot be allocated, at none. */
static void bpe_word_cache_attach(bpe_word_cache_t *c, bpe_worker_t *const *wlist, int32_t active) {
    c->slots = calloc((size_t)1 << BPE_WORD_CACHE_BITS, sizeof(*c->slots));
    c->mask  = ((uint64_t)1 << BPE_WORD_CACHE_BITS) - 1u;
    for (int32_t t = 0; t < active; t++) {
        wlist[t]->word_cache = c->slots ? c : NULL;
        wlist[t]->word_arena = NULL;
    }
}

static void bpe_word_arena_free(bpe_worker_t *w) {
    while (w->word_arena) {
        bpe_word_arena_t *next = w->word_arena->next;
        free(w->word_arena);
        w->word_arena = next;
    }
}

/* Frees the call's long-word cache and every worker's entries, once no thread reads them. */
static void bpe_word_cache_detach(bpe_word_cache_t *c, bpe_worker_t *const *wlist, int32_t active) {
    for (int32_t t = 0; t < active; t++) {
        bpe_word_arena_free(wlist[t]);
        wlist[t]->word_cache = NULL;
    }
    free(c->slots);
    c->slots = NULL;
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

    bpe_word_cache_t word_cache = {0};
    if (opts->use_word_cache) bpe_word_cache_attach(&word_cache, wlist, active);

    if (active == 1) {
        int32_t first_err = BPE_OK;
        for (int32_t c = 0; c < n_chunks; c++) {
            int32_t rc = bpe_encode_range(m, wlist[0], rows, opts, &chunks[c]);
            if (rc != BPE_OK && first_err == BPE_OK) first_err = rc;
        }
        bpe_word_cache_detach(&word_cache, wlist, active);
        if (owned) {
            bpe_worker_free(owned[0]);
            free(owned);
        }
        return first_err;
    }

    bpe_batch_ctx_t ctx = {
        .m = m, .rows = rows, .opts = opts, .chunks = chunks, .n_chunks = n_chunks,
    };
    atomic_init(&ctx.next_chunk, 0);

    pthread_t *threads = (pthread_t *)calloc((size_t)active, sizeof(pthread_t));
    uint8_t   *started = (uint8_t *)calloc((size_t)active, 1);
    bpe_thread_arg_t *targs = (bpe_thread_arg_t *)calloc((size_t)active, sizeof(bpe_thread_arg_t));
    if (!threads || !started || !targs) {
        free(threads); free(started); free(targs);
        bpe_word_cache_detach(&word_cache, wlist, active);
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
    bpe_chunk_worker_main(&targs[0]);
    for (int32_t t = 1; t < active; t++) {
        if (started[t]) pthread_join(threads[t], NULL);
    }

    free(threads); free(started); free(targs);
    bpe_word_cache_detach(&word_cache, wlist, active);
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
    bpe_word_arena_free(w);
    free(w);
}
#endif

static uint64_t bpe_pow2_for_load75(uint64_t n) {
    uint64_t need = n + (n / 3u) + 16u;
    uint64_t cap = 16u;
    while (cap < need) {
        if (cap > (UINT64_MAX >> 1)) return 0;
        cap <<= 1;
    }
    return cap;
}

#if BPE_UNIT_HOLDS(2)
/* ---- Flat sorted-edge ASCII trie builder ---- */

typedef struct {
    int32_t  match_id;
    uint8_t  match_flags;
    uint32_t first_edge; /* UINT32_MAX = none */
    uint16_t edge_count;
} bpe_trie_build_node_t;

typedef struct {
    uint8_t  ch;
    uint32_t next_node;
    uint32_t sibling; /* UINT32_MAX = end */
} bpe_trie_build_edge_t;

static int bpe_build_added_trie(bpe_model_t *m) {
    uint64_t total_chars = 0;
    for (int32_t a = 0; a < m->n_added; a++) {
        if (m->added_entries[a].len > 0) total_chars += (uint64_t)m->added_entries[a].len;
    }
    uint64_t max_nodes = total_chars + 1u;
    if (max_nodes > (uint64_t)UINT32_MAX - 1u) return -1;

    bpe_trie_build_node_t *bn = (bpe_trie_build_node_t *)malloc((size_t)max_nodes * sizeof(*bn));
    bpe_trie_build_edge_t *be = (bpe_trie_build_edge_t *)malloc((size_t)(total_chars > 0 ? total_chars : 1u) * sizeof(*be));
    if (!bn || !be) {
        free(bn); free(be);
        return -1;
    }

    uint32_t n_nodes = 1u;
    uint32_t n_edges = 0u;
    bn[0] = (bpe_trie_build_node_t){.match_id = -1, .match_flags = 0, .first_edge = UINT32_MAX, .edge_count = 0};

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
                bn[nid] = (bpe_trie_build_node_t){.match_id = -1, .match_flags = 0, .first_edge = UINT32_MAX, .edge_count = 0};
                uint32_t eid = n_edges++;
                be[eid] = (bpe_trie_build_edge_t){.ch = ch, .next_node = nid, .sibling = bn[cur].first_edge};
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

    bpe_trie_node_t *nodes = (bpe_trie_node_t *)malloc((size_t)n_nodes * sizeof(*nodes));
    bpe_trie_edge_t *edges = (bpe_trie_edge_t *)malloc((size_t)(n_edges > 0 ? n_edges : 1u) * sizeof(*edges));
    if (!nodes || !edges) {
        free(bn); free(be); free(nodes); free(edges);
        return -1;
    }

    uint32_t cursor = 0u;
    for (uint32_t u = 0; u < n_nodes; u++) {
        uint32_t start = cursor;
        uint16_t cnt = bn[u].edge_count;
        for (uint32_t ei = bn[u].first_edge; ei != UINT32_MAX; ei = be[ei].sibling) {
            edges[cursor++] = (bpe_trie_edge_t){.ch = be[ei].ch, .pad = {0, 0, 0}, .next_node = be[ei].next_node};
        }
        /* Insertion-sort outgoing edges by byte value for deterministic linear/binary search. */
        for (uint32_t i = 1u; i < cnt; i++) {
            bpe_trie_edge_t key = edges[start + i];
            uint32_t j = i;
            while (j > 0u && edges[start + j - 1u].ch > key.ch) {
                edges[start + j] = edges[start + j - 1u];
                j--;
            }
            edges[start + j] = key;
        }
        nodes[u] = (bpe_trie_node_t){
            .match_id = bn[u].match_id,
            .edge_start = start,
            .edge_count = cnt,
            .match_flags = bn[u].match_flags,
            .pad = 0,
        };
    }

    free(bn);
    free(be);
    m->trie_nodes   = nodes;
    m->trie_edges   = edges;
    m->trie_n_nodes = n_nodes;
    m->trie_n_edges = n_edges;
    return 0;
}

/* ---- Model construction & VocabSlot builder ---- */

static int bpe_cmp_added_desc_len(const void *pa, const void *pb) {
    const bpe_added_entry_t *a = (const bpe_added_entry_t *)pa;
    const bpe_added_entry_t *b = (const bpe_added_entry_t *)pb;
    if (b->len != a->len) return (b->len > a->len) ? 1 : -1;
    if (a->id != b->id) return (a->id < b->id) ? -1 : 1;
    return 0;
}

static inline uint8_t bpe_probe_u16_cls(const uint8_t *s1, const uint8_t *s2, uint32_t cp) {
    return s2[((uint32_t)s1[cp >> BPE_U16_BLOCK_SHIFT] << BPE_U16_BLOCK_SHIFT) |
              (cp & (BPE_U16_BLOCK_SIZE - 1u))] & BPE_CLS_MASK;
}

/* Whether the compact merge table holds these merges: every byte id, every id of a merge and every rank below 2^20. */
static int bpe_merges_fit_pairs(
    const int32_t *byte_ids, const int32_t *left, const int32_t *right, const int32_t *out, int64_t n_merges
) {
    if (n_merges > (int64_t)BPE_PAIR_ID_MASK) return 0;
    for (int i = 0; i < 256; i++) {
        if ((uint32_t)byte_ids[i] > BPE_PAIR_ID_MASK) return 0;
    }
    for (int64_t r = 0; r < n_merges; r++) {
        if ((uint32_t)left[r] > BPE_PAIR_ID_MASK || (uint32_t)right[r] > BPE_PAIR_ID_MASK ||
            (uint32_t)out[r] > BPE_PAIR_ID_MASK) {
            return 0;
        }
    }
    return 1;
}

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
) {
    if (!byte_ids || n_merges < 0 || n_added < 0 || !u16_stage1 || !u16_stage2 || u16_n_blocks == 0) {
        return NULL;
    }
    if (pattern != BPE_PATTERN_QWEN2 && pattern != BPE_PATTERN_O200K && pattern != BPE_PATTERN_TEKKEN) {
        return NULL;
    }
    if (pattern == BPE_PATTERN_QWEN2 ? !BPE_FAMILY_QWEN2 : !BPE_FAMILY_CASED) {
        return NULL; /* this build left the pattern's lexer out */
    }
    if (n_merges > 0 && (!merge_left || !merge_right || !merge_out)) return NULL;
    if (n_added > 0 && (!added_offsets || !added_ids)) return NULL;

    for (uint32_t i = 0; i < BPE_U16_STAGE1_SIZE; i++) {
        if ((uint32_t)u16_stage1[i] >= u16_n_blocks) return NULL;
    }

    /* Verify that the caller's 2-stage Unicode table matches the requested split pattern's class enum. */
    if (pattern == BPE_PATTERN_QWEN2) {
        if (bpe_probe_u16_cls(u16_stage1, u16_stage2, 'A') != BPE_CLS_LETTER ||
            bpe_probe_u16_cls(u16_stage1, u16_stage2, 'a') != BPE_CLS_LETTER ||
            bpe_probe_u16_cls(u16_stage1, u16_stage2, '0') != BPE_CLS_NUMBER ||
            bpe_probe_u16_cls(u16_stage1, u16_stage2, ' ') != BPE_CLS_SPACE  ||
            bpe_probe_u16_cls(u16_stage1, u16_stage2, '\n') != BPE_CLS_NEWLINE) {
            return NULL;
        }
    } else {
        if (bpe_probe_u16_cls(u16_stage1, u16_stage2, 'A') != BPE_O_UPPER   ||
            bpe_probe_u16_cls(u16_stage1, u16_stage2, 'a') != BPE_O_LOWER   ||
            bpe_probe_u16_cls(u16_stage1, u16_stage2, '0') != BPE_O_NUMBER  ||
            bpe_probe_u16_cls(u16_stage1, u16_stage2, ' ') != BPE_O_SPACE   ||
            bpe_probe_u16_cls(u16_stage1, u16_stage2, '\n') != BPE_O_NEWLINE ||
            bpe_probe_u16_cls(u16_stage1, u16_stage2, 0x0301u) != BPE_O_MARK) {
            return NULL;
        }
    }

    bpe_model_t *m = (bpe_model_t *)calloc(1, sizeof(bpe_model_t));
    if (!m) return NULL;

    m->nfc_mask           = has_nfc ? BPE_FLAG_NFC_UNSAFE : 0u;
    m->pattern            = pattern;
    m->ignore_merges      = ignore_merges ? 1 : 0;
    m->added_single_first = -1;

#if BPE_HAVE_X86_AVX2_TARGET
    __builtin_cpu_init();
    m->use_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    m->use_avx2 = 0;
#endif

    if (pattern == BPE_PATTERN_QWEN2) {
        for (int c = 0; c < 128; c++) {
            int is_letter = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
            m->ascii_class[c] = is_letter ? BPE_CLS_LETTER
                              : (c >= '0' && c <= '9') ? BPE_CLS_NUMBER
                              : (c == '\r' || c == '\n') ? BPE_CLS_NEWLINE
                              : (c == ' ' || (c >= '\t' && c <= '\f')) ? BPE_CLS_SPACE
                              : BPE_CLS_OTHER;
        }
    } else {
        for (int c = 0; c < 128; c++) {
            m->ascii_class[c] = (c >= 'A' && c <= 'Z') ? BPE_O_UPPER
                              : (c >= 'a' && c <= 'z') ? BPE_O_LOWER
                              : (c >= '0' && c <= '9') ? BPE_O_NUMBER
                              : (c == '\r' || c == '\n') ? BPE_O_NEWLINE
                              : (c == ' ' || (c >= '\t' && c <= '\f')) ? BPE_O_SPACE
                              : BPE_O_OTHER;
        }
    }
    memcpy(m->byte_ids, byte_ids, 256 * sizeof(int32_t));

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

    uint64_t mcap = bpe_pow2_for_load75((uint64_t)n_merges);
    if (mcap == 0) {
        bpe_model_free(m);
        return NULL;
    }
    m->merge_mask = mcap - 1u;
    if (bpe_merges_fit_pairs(byte_ids, merge_left, merge_right, merge_out, n_merges)) {
        m->pairs = (uint64_t *)malloc(mcap * sizeof(uint64_t));
        m->pair_merged = (int32_t *)malloc((size_t)(n_merges > 0 ? n_merges : 1) * sizeof(int32_t));
        if (!m->pairs || !m->pair_merged) {
            bpe_model_free(m);
            return NULL;
        }
        memset(m->pairs, 0xff, mcap * sizeof(uint64_t));
        if (n_merges > 0) memcpy(m->pair_merged, merge_out, (size_t)n_merges * sizeof(int32_t));
        for (int64_t r = 0; r < n_merges; r++) {
            /* a pair listed twice keeps its last rank, as the 16-byte table and tokenizers' merge map do */
            uint64_t key = ((uint64_t)(uint32_t)merge_left[r] << BPE_PAIR_ID_BITS) | (uint32_t)merge_right[r];
            uint64_t h = bpe_mix64(key) & m->merge_mask;
            while (m->pairs[h] != UINT64_MAX && (m->pairs[h] >> BPE_PAIR_ID_BITS) != key) h = (h + 1u) & m->merge_mask;
            m->pairs[h] = key << BPE_PAIR_ID_BITS | (uint64_t)r;
        }
    }
    m->merges = m->pairs ? NULL : (bpe_merge_entry_t *)malloc(mcap * sizeof(bpe_merge_entry_t));
    if (!m->pairs && !m->merges) {
        bpe_model_free(m);
        return NULL;
    }
    if (m->merges) memset(m->merges, 0xff, mcap * sizeof(bpe_merge_entry_t));
    for (int64_t r = 0; m->merges && r < n_merges; r++) {
        uint64_t key = ((uint64_t)(uint32_t)merge_left[r] << 32) | (uint32_t)merge_right[r];
        uint64_t h = bpe_mix64(key) & m->merge_mask;
        while (m->merges[h].key != UINT64_MAX && m->merges[h].key != key) {
            h = (h + 1u) & m->merge_mask;
        }
        m->merges[h] = (bpe_merge_entry_t){key, (int32_t)r, merge_out[r]};
    }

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

    int all_other_plain_ascii = 1;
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
        if (alen == 0) continue;

        uint8_t first = m->added_bytes[off];
        if (!m->added_first[first]) {
            m->added_first[first] = 1;
            if (distinct_first < 2) m->added_trig[distinct_first] = first;
            distinct_first++;
            m->added_single_first = (distinct_first == 1) ? (int32_t)first : -1;
        }
        /* Inline trie invariant: every non-empty added token is plain ASCII with no strip/single_word/
         * normalized flags, and starts with a CLS_OTHER byte (0 in all 3 patterns) other than '\''
         * (contraction introducer) and '/' (Alt 4 [\r\n/]* tail). */
        if ((fl & complex_flags) != 0 || first >= 0x80u ||
            m->ascii_class[first] != 0u || first == '\'' || first == '/') {
            all_other_plain_ascii = 0;
        } else {
            for (int32_t j = 0; j < alen; j++) {
                if (m->added_bytes[off + j] >= 0x80u) {
                    all_other_plain_ascii = 0;
                    break;
                }
            }
        }
    }
    m->added_n_triggers = distinct_first;

    qsort(m->added_entries, (size_t)n_added, sizeof(bpe_added_entry_t), bpe_cmp_added_desc_len);

    if (all_other_plain_ascii && distinct_first > 0) {
        if (bpe_build_added_trie(m) == 0) {
            m->added_mode = BPE_ADDED_MODE_OTHER_INLINE;
        } else {
            m->added_mode = BPE_ADDED_MODE_FALLBACK;
        }
    } else if (distinct_first == 0 && !m->added_has_normalized) {
        m->added_mode = BPE_ADDED_MODE_NONE;
    } else {
        m->added_mode = BPE_ADDED_MODE_FALLBACK;
    }

    for (int c = 0; c < 256; c++) {
        uint8_t cls = c < 128 ? m->ascii_class[c] : BPE_CUT_STOP;
        m->ascii_cut_class[0][c] = cls;
        m->ascii_cut_class[1][c] = m->added_first[c] ? BPE_CUT_STOP : cls;
    }
    return m;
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
    return bpe_model_create_ex(
        byte_ids, merge_left, merge_right, merge_out, n_merges,
        added_bytes, added_offsets, added_ids, added_flags, n_added,
        u16_stage1, u16_stage2, u16_n_blocks, has_nfc,
        BPE_PATTERN_QWEN2, 0
    );
}

#endif

#if BPE_UNIT_HOLDS(8)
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

    uint8_t *is_self = NULL;
    if (!m->ignore_merges) {
        is_self = (uint8_t *)calloc(n_tokens > 0 ? (size_t)n_tokens : 1u, 1);
        if (!is_self) return BPE_ERR_NOMEM;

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
    }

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
        uint32_t self_bit = (m->ignore_merges || is_self[k]) ? BPE_VOCAB_META_IS_SELF : 0u;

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
    free(m->nfc_stage1);
    free(m->nfc_stage2);
    free(m->nfc_pairs);
    free(m->nfc_starters);
    free(m->merges);
    free(m->pairs);
    free(m->pair_merged);
    free(m->vocab);
    free(m->vocab_arena);
    free(m->added_bytes);
    free(m->added_entries);
    free(m->trie_nodes);
    free(m->trie_edges);
    free(m);
}

int32_t bpe_model_pattern(const bpe_model_t *m) {
    return m ? m->pattern : -1;
}

int32_t bpe_model_ignore_merges(const bpe_model_t *m) {
    return m ? m->ignore_merges : 0;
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

int32_t bpe_model_attach_nfc_check(
    bpe_model_t *m, const uint8_t *stage1, const uint8_t *stage2, uint32_t n_blocks, const uint64_t *pairs,
    uint32_t n_pairs, const uint32_t *starters, uint32_t n_starters
) {
    if (!m || !stage1 || !stage2 || n_blocks == 0 || n_blocks > 256u) return BPE_ERR_ARGS;
    if ((n_pairs && !pairs) || (n_starters && !starters)) return BPE_ERR_ARGS;
    for (uint32_t b = 0; b < BPE_U16_STAGE1_SIZE; b++) {
        if (stage1[b] >= n_blocks) return BPE_ERR_ARGS;
    }
    uint8_t *s1 = (uint8_t *)malloc(BPE_U16_STAGE1_SIZE);
    uint8_t *s2 = (uint8_t *)malloc((size_t)n_blocks * 256u);
    uint64_t *p = n_pairs ? (uint64_t *)malloc((size_t)n_pairs * sizeof(uint64_t)) : NULL;
    uint32_t *s = n_starters ? (uint32_t *)malloc((size_t)n_starters * sizeof(uint32_t)) : NULL;
    if (!s1 || !s2 || (n_pairs && !p) || (n_starters && !s)) {
        free(s1);
        free(s2);
        free(p);
        free(s);
        return BPE_ERR_NOMEM;
    }
    memcpy(s1, stage1, BPE_U16_STAGE1_SIZE);
    memcpy(s2, stage2, (size_t)n_blocks * 256u);
    if (n_pairs) memcpy(p, pairs, (size_t)n_pairs * sizeof(uint64_t));
    if (n_starters) memcpy(s, starters, (size_t)n_starters * sizeof(uint32_t));
    int sorted = 1;
    for (uint32_t i = 1; i < n_pairs; i++) sorted &= p[i - 1] < p[i];
    for (uint32_t i = 1; i < n_starters; i++) sorted &= (s[i - 1] >> 8) < (s[i] >> 8);
    if (!sorted) {
        free(s1);
        free(s2);
        free(p);
        free(s);
        return BPE_ERR_ARGS;
    }
    free(m->nfc_stage1);
    free(m->nfc_stage2);
    free(m->nfc_pairs);
    free(m->nfc_starters);
    m->nfc_stage1     = s1;
    m->nfc_stage2     = s2;
    m->nfc_n_blocks   = n_blocks;
    m->nfc_pairs      = p;
    m->nfc_n_pairs    = n_pairs;
    m->nfc_starters   = s;
    m->nfc_n_starters = n_starters;
    return BPE_OK;
}

uint64_t bpe_model_vocab_table_bytes(const bpe_model_t *m) {
    if (!m || !m->vocab) return 0;
    return (m->vocab_mask + 1u) * sizeof(bpe_vocab_slot_t);
}

uint64_t bpe_model_merge_table_bytes(const bpe_model_t *m) {
    if (!m || (!m->merges && !m->pairs)) return 0;
    return (m->merge_mask + 1u) * (m->pairs ? sizeof(uint64_t) : sizeof(bpe_merge_entry_t));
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
#endif

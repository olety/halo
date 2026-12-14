/* bpe_runtime.h — shared C11 primitives for byte_level_bpe.c and gemma_spm_bpe.c.
 * Units opt into sections via BPE_RT_NEED_{SCAN,MERGE,MODEL_BUILD,VOCAB_BUILD,DISPATCH,ATOMIC}. */
#ifndef HALO_BPE_RUNTIME_H
#define HALO_BPE_RUNTIME_H
#if defined(__GNUC__) && !defined(BPE_RT_USE_STD_HEADERS) && !defined(BPE_RT_NEED_VOCAB_BUILD) && !defined(BPE_RT_NEED_DISPATCH)
#if defined(BPE_RT_NEED_ATOMIC)
#include <stdatomic.h>
#endif
typedef __SIZE_TYPE__ size_t;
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
#ifndef NULL
#define NULL ((void *)0)
#endif
void *malloc(size_t) __attribute__((__nothrow__, __leaf__, __malloc__));
void *calloc(size_t, size_t) __attribute__((__nothrow__, __leaf__, __malloc__));
void *realloc(void *, size_t) __attribute__((__nothrow__, __leaf__));
void free(void *) __attribute__((__nothrow__, __leaf__));
int posix_memalign(void **, size_t, size_t) __attribute__((__nothrow__, __leaf__));
void qsort(void *, size_t, size_t, int (*)(const void *, const void *));
void *memchr(const void *, int, size_t) __attribute__((__nothrow__, __leaf__, __pure__));
#define memcpy __builtin_memcpy
#define memset __builtin_memset
#define memcmp __builtin_memcmp
#else
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(BPE_RT_NEED_VOCAB_BUILD) || defined(BPE_RT_NEED_DISPATCH)
#include <pthread.h>
#endif
#if defined(BPE_RT_NEED_DISPATCH) || defined(BPE_RT_NEED_ATOMIC)
#include <stdatomic.h>
#endif
#endif
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "little-endian host required");
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
typedef char bpe_v32c __attribute__((vector_size(32)));
typedef unsigned char bpe_v16u __attribute__((vector_size(16)));
typedef char bpe_v16c __attribute__((vector_size(16)));
typedef signed char bpe_v16sc __attribute__((vector_size(16)));
#define BPE_HAVE_X86_SIMD 1
#else
#define BPE_HAVE_X86_SIMD 0
#endif

enum {
    BPE_OK = 0, BPE_ERR_ARGS = -1, BPE_ERR_NOMEM = -2, BPE_ERR_OVERFLOW = -3, BPE_ERR_FALLBACK_CAP = -4,
    BPE_FB_NONE = 0, BPE_FB_NFC_UNSAFE = 1, BPE_FB_INVALID_UTF8 = 2, BPE_FB_ADDED_TOKEN = 3, BPE_FB_WORD_TOO_LONG = 4,
    BPE_ADDED_FLAG_NORMALIZED = 2, BPE_ADDED_COMPLEX_FLAGS = 0x1E,
    BPE_ADDED_MODE_NONE = 0, BPE_ADDED_MODE_INLINE = 1, BPE_ADDED_MODE_FALLBACK = 2,
    BPE_SCAN_NON_ASCII = 1, BPE_SCAN_HAS_TRIGGER = 2,
    BPE_L1_CACHE_SLOTS = 1 << 13, BPE_L1_CACHE_MASK = (1 << 13) - 1, BPE_L1_KEY_MAX = 8, BPE_L1_TOK_MAX = 3,
    BPE_VOCAB_MAX_KEY_LEN = 65535, BPE_STACK_MERGE_MAX = 128, BPE_MAX_WORD_SYMS = INT32_MAX / 4,
    BPE_COMPACT_MAX_ID = (1 << 20) - 2, BPE_COMPACT_MAX_RK = (1 << 24) - 2,
};

typedef struct { const uint8_t *ptr; int64_t len; } bpe_str_t;
typedef struct { const int32_t *eos; int64_t n_eos, cap; int32_t has_cap, encode_special_tokens, text_is_nfc; } bpe_encode_opts_t;
typedef struct {
    int64_t row_begin, row_end; int32_t *ids; int64_t ids_cap, ids_len; int32_t *offsets;
    int64_t *fallback_rows; uint8_t *fallback_reasons;
    int64_t fallback_cap, n_fallback, n_empty, rows_done, longest_uncut; int32_t has_invalid_utf8, status;
} bpe_chunk_out_t;
typedef struct { int32_t *ids; int64_t ids_cap, row_start, write_pos, uncut_len, cap; int32_t has_cap, err; } bpe_row_sink_t;
typedef struct { uint64_t packed_key, payload; } bpe_l1_slot_t;
typedef struct { union { uint64_t inline_bytes; struct { uint32_t arena_off, hash32; } ext; } u; uint32_t id, meta; } bpe_vocab_slot_t;
typedef struct { bpe_vocab_slot_t *slots; uint64_t mask; uint8_t *arena; uint64_t arena_size; } bpe_vocab_t;
typedef struct { uint64_t *cmerges; int32_t *merge_out; uint64_t mask; } bpe_merge_table_t;
typedef struct { int32_t id, prev, next, len; } bpe_symbol_t;
typedef struct { int32_t rank, pos, merged; } bpe_queued_merge_t;
typedef struct { bpe_symbol_t *symbols; int64_t symbols_cap; bpe_queued_merge_t *queue; int64_t queue_cap; } bpe_merge_scratch_t;
typedef struct { int32_t offset, len, id; uint8_t flags; } bpe_added_entry_t;
typedef struct { int32_t match_id; uint32_t edge_start; uint16_t edge_count; uint8_t match_flags, pad; } bpe_trie_node_t;
typedef struct { uint8_t ch, pad[3]; uint32_t next_node; } bpe_trie_edge_t;
typedef struct {
    uint8_t *bytes; bpe_added_entry_t *entries; int32_t n_added, has_normalized, mode;
    bpe_trie_node_t *trie_nodes; bpe_trie_edge_t *trie_edges; uint32_t trie_n_nodes, trie_n_edges;
    uint8_t first[256], trig[2]; int32_t n_triggers, single_first;
} bpe_added_t;
_Static_assert(sizeof(bpe_l1_slot_t) == 16 && sizeof(bpe_vocab_slot_t) == 16, "slot size");

static const uint64_t BPE_LEN_MASK[9] = {
    0ULL, 0xFFULL, 0xFFFFULL, 0xFFFFFFULL, 0xFFFFFFFFULL, 0xFFFFFFFFFFULL, 0xFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFULL, ~0ULL,
};
static inline uint64_t bpe_mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; return x ^ (x >> 31);
}
static inline uint64_t bpe_hash_u64(uint64_t key, uint32_t len) { return bpe_mix64(key ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL)); }
static inline uint64_t bpe_hash_u128(uint64_t k0, uint64_t k1, uint32_t len) {
    return bpe_mix64(k0 ^ bpe_mix64(k1 ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL)));
}
static inline uint64_t bpe_hash_bytes_long(const uint8_t *p, int64_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n; int64_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t v; memcpy(&v, p + i, 8); h = (h ^ v) * 0xbf58476d1ce4e5b9ULL; h ^= h >> 30; }
    if (i < n) { uint64_t v = 0; memcpy(&v, p + i, (size_t)(n - i)); h ^= v; }
    return bpe_mix64(h);
}
static inline uint64_t bpe_load_key8(const uint8_t *p, int64_t n, const uint8_t *end) {
    uint64_t v = 0;
    if (__builtin_expect(end - p >= 8, 1)) { memcpy(&v, p, 8); return v & BPE_LEN_MASK[n]; }
    memcpy(&v, p, (size_t)n); return v;
}
static inline uint64_t bpe_pow2_for_load75(uint64_t n) {
    uint64_t need = n + (n / 3u) + 16u, cap = 16u;
    while (cap < need) { if (cap > (UINT64_MAX >> 1)) return 0; cap <<= 1; }
    return cap;
}
static inline int bpe_decode_utf8(const uint8_t *t, int64_t pos, int64_t n, int64_t *step_out, uint32_t *cp_out) {
    uint8_t b0 = t[pos];
    if (__builtin_expect(b0 < 0x80u, 1)) { *step_out = 1; *cp_out = b0; return 0; }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (__builtin_expect(pos + 2 > n || (t[pos + 1] & 0xC0u) != 0x80u, 0)) return -1;
        *cp_out = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(t[pos + 1] & 0x3Fu); *step_out = 2; return 0;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (__builtin_expect(pos + 3 > n, 0)) return -1;
        uint8_t b1 = t[pos + 1], b2 = t[pos + 2];
        if (__builtin_expect(((b1 & 0xC0u) != 0x80u) | ((b2 & 0xC0u) != 0x80u) | (b0 == 0xE0u && b1 < 0xA0u) | (b0 == 0xEDu && b1 >= 0xA0u), 0)) return -1;
        *cp_out = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu); *step_out = 3; return 0;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (__builtin_expect(pos + 4 > n, 0)) return -1;
        uint8_t b1 = t[pos + 1], b2 = t[pos + 2], b3 = t[pos + 3];
        if (__builtin_expect(((b1 & 0xC0u) != 0x80u) | ((b2 & 0xC0u) != 0x80u) | ((b3 & 0xC0u) != 0x80u) | (b0 == 0xF0u && b1 < 0x90u) | (b0 == 0xF4u && b1 >= 0x90u), 0)) return -1;
        *cp_out = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) | ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu); *step_out = 4; return 0;
    }
    return -1;
}
static inline int bpe_sink_push1(bpe_row_sink_t *s, int32_t id) {
    if (!s->has_cap || s->cap < 0 || s->uncut_len < s->cap) {
        if (__builtin_expect(s->write_pos >= s->ids_cap, 0)) { s->err = BPE_ERR_OVERFLOW; return -1; }
        s->ids[s->write_pos++] = id;
    }
    s->uncut_len++; return 0;
}
static inline int bpe_sink_push_small(bpe_row_sink_t *s, const int32_t *toks, int32_t k) {
    if (__builtin_expect(!s->has_cap || s->cap < 0 || s->uncut_len + k <= s->cap, 1)) {
        if (__builtin_expect(s->write_pos + k > s->ids_cap, 0)) { s->err = BPE_ERR_OVERFLOW; return -1; }
        int32_t *d = s->ids + s->write_pos;
        d[0] = toks[0];
        if (k >= 2) d[1] = toks[1];
        if (k == 3) d[2] = toks[2];
        s->write_pos += k; s->uncut_len += k; return 0;
    }
    for (int32_t i = 0; i < k; i++) if (bpe_sink_push1(s, toks[i]) != 0) return -1;
    return 0;
}
static inline int bpe_l1_can_pack(int32_t ntok, const int32_t *toks) {
    return ntok >= 1 && ntok <= 3 && (uint32_t)toks[0] <= 0xFFFFFu && (ntok < 2 || (uint32_t)toks[1] <= 0xFFFFFu) && (ntok < 3 || (uint32_t)toks[2] <= 0x3FFFFu);
}
static inline uint64_t bpe_l1_pack(uint32_t len, int32_t ntok, const int32_t *toks) {
    uint64_t p = (uint64_t)len | ((uint64_t)(uint32_t)ntok << 4) | ((uint64_t)(uint32_t)toks[0] << 6);
    if (ntok >= 2) p |= (uint64_t)(uint32_t)toks[1] << 26;
    if (ntok == 3) p |= (uint64_t)(uint32_t)toks[2] << 46;
    return p;
}
static inline int bpe_l1_emit(bpe_row_sink_t *sink, uint64_t p) {
    int32_t toks[3] = {(int32_t)((p >> 6) & 0xFFFFFu), (int32_t)((p >> 26) & 0xFFFFFu), (int32_t)(p >> 46)};
    return bpe_sink_push_small(sink, toks, (int32_t)((p >> 4) & 3u));
}
static inline int32_t bpe_vocab_find_le8(const bpe_vocab_t *v, uint64_t key, uint64_t h, uint32_t len) {
    if (__builtin_expect(!v->slots, 0)) return -1;
    for (uint64_t k = h & v->mask;; k = (k + 1u) & v->mask) {
        uint32_t meta = v->slots[k].meta;
        if (!meta) return -1;
        if (meta == len && v->slots[k].u.inline_bytes == key) return (int32_t)v->slots[k].id;
    }
}
static inline int32_t bpe_vocab_find_ext(const bpe_vocab_t *v, uint64_t k0, uint64_t k1, uint64_t h, const uint8_t *p, int64_t n) {
    if (__builtin_expect(!v->slots, 0)) return -1;
    uint32_t h32 = (uint32_t)(h >> 32); uint64_t m1 = n <= 16 ? BPE_LEN_MASK[n - 8] : 0;
    for (uint64_t k = h & v->mask;; k = (k + 1u) & v->mask) {
        uint32_t meta = v->slots[k].meta;
        if (!meta) return -1;
        if (meta == (uint32_t)n && v->slots[k].u.ext.hash32 == h32) {
            const uint8_t *ap = v->arena + v->slots[k].u.ext.arena_off;
            if (n <= 16) { uint64_t a0, a1; memcpy(&a0, ap, 8); memcpy(&a1, ap + 8, 8); if (a0 == k0 && (a1 & m1) == k1) return (int32_t)v->slots[k].id; }
            else if (memcmp(ap, p, (size_t)n) == 0) return (int32_t)v->slots[k].id;
        }
    }
}
static inline int64_t bpe_added_match_trie(const bpe_added_t *ad, const uint8_t *p, int64_t rem, int32_t *out_id) {
    uint32_t node = 0; int64_t best_len = 0; int32_t best_id = -1;
    for (int64_t k = 0; k < rem; k++) {
        uint8_t ch = p[k]; const bpe_trie_node_t *nd = &ad->trie_nodes[node];
        uint32_t cnt = nd->edge_count, next = UINT32_MAX; if (!cnt) break;
        const bpe_trie_edge_t *e = ad->trie_edges + nd->edge_start;
        if (cnt <= 8u) {
            for (uint32_t i = 0; i < cnt && e[i].ch <= ch; i++) if (e[i].ch == ch) { next = e[i].next_node; break; }
        } else {
            for (uint32_t lo = 0, hi = cnt; lo < hi;) {
                uint32_t mid = (lo + hi) >> 1;
                if (e[mid].ch < ch) lo = mid + 1u; else if (e[mid].ch > ch) hi = mid; else { next = e[mid].next_node; break; }
            }
        }
        if (next == UINT32_MAX) break;
        node = next;
        if (ad->trie_nodes[node].match_id >= 0) { best_id = ad->trie_nodes[node].match_id; best_len = k + 1; }
    }
    if (best_len > 0) *out_id = best_id;
    return best_len;
}

#ifdef BPE_RT_NEED_SCAN
static inline __attribute__((always_inline)) uint32_t bpe_scan_tail(const uint8_t *p, int64_t i, int64_t n, int nt, uint8_t t0, uint8_t t1, uint32_t f) {
    for (; i < n; i++) {
        if (p[i] >= 0x80u) f |= BPE_SCAN_NON_ASCII;
        if ((nt >= 1 && p[i] == t0) || (nt == 2 && p[i] == t1)) f |= BPE_SCAN_HAS_TRIGGER;
    }
    return f;
}
static inline __attribute__((always_inline)) uint32_t bpe_scan_swar_k(const uint8_t *p, int64_t n, int nt, uint8_t t0, uint8_t t1) {
    const uint64_t lo1 = 0x0101010101010101ULL, hi = 0x8080808080808080ULL, p0 = lo1 * t0, p1 = lo1 * t1;
    uint64_t ho = 0, to = 0; int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v; memcpy(&v, p + i, 8); ho |= v;
        if (nt >= 1) { uint64_t x = v ^ p0; to |= (x - lo1) & ~x & hi; }
        if (nt == 2) { uint64_t x = v ^ p1; to |= (x - lo1) & ~x & hi; }
    }
    return bpe_scan_tail(p, i, n, nt, t0, t1, ((ho & hi) ? BPE_SCAN_NON_ASCII : 0u) | (to ? BPE_SCAN_HAS_TRIGGER : 0u));
}
#if BPE_HAVE_X86_SIMD
#define BPE_SPLAT32(c) {c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c}
static inline __attribute__((always_inline, target("avx2"))) uint32_t bpe_scan_avx2_k(const uint8_t *p, int64_t n, int nt, uint8_t t0, uint8_t t1) {
    bpe_v32c ho = {0}, to = {0}; const bpe_v32c v0 = BPE_SPLAT32((char)t0), v1 = BPE_SPLAT32((char)t1); int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        bpe_v32c v; memcpy(&v, p + i, 32); ho |= v;
        if (nt >= 1) to |= (bpe_v32c)(v == v0);
        if (nt == 2) to |= (bpe_v32c)(v == v1);
    }
    return bpe_scan_tail(p, i, n, nt, t0, t1, (__builtin_ia32_pmovmskb256(ho) ? BPE_SCAN_NON_ASCII : 0u) | ((nt > 0 && __builtin_ia32_pmovmskb256(to)) ? BPE_SCAN_HAS_TRIGGER : 0u));
}
__attribute__((target("avx2"))) static uint32_t bpe_scan_avx2_dispatch(const uint8_t *p, int64_t n, int nt, uint8_t t0, uint8_t t1) {
    return nt == 0 ? bpe_scan_avx2_k(p, n, 0, 0, 0) : nt == 1 ? bpe_scan_avx2_k(p, n, 1, t0, 0) : bpe_scan_avx2_k(p, n, 2, t0, t1);
}
#endif
static uint32_t bpe_scan_dispatch(int use_avx2, const bpe_added_t *ad, const uint8_t *p, int64_t n) {
    int nt = ad->mode == BPE_ADDED_MODE_INLINE ? ad->n_triggers : 0;
    if (nt <= 2) {
        uint8_t t0 = nt >= 1 ? ad->trig[0] : 0, t1 = nt == 2 ? ad->trig[1] : 0;
#if BPE_HAVE_X86_SIMD
        if (use_avx2 && n >= 32) return bpe_scan_avx2_dispatch(p, n, nt, t0, t1);
#else
        (void)use_avx2;
#endif
        return nt == 0 ? bpe_scan_swar_k(p, n, 0, 0, 0) : nt == 1 ? bpe_scan_swar_k(p, n, 1, t0, 0) : bpe_scan_swar_k(p, n, 2, t0, t1);
    }
    uint32_t f = 0;
    for (int64_t i = 0; i < n; i++) {
        if (p[i] >= 0x80u) f |= BPE_SCAN_NON_ASCII;
        if (ad->first[p[i]]) f |= BPE_SCAN_HAS_TRIGGER;
    }
    return f;
}
#endif

#ifdef BPE_RT_NEED_MERGE
static inline int32_t bpe_find_merge(const bpe_merge_table_t *mt, int32_t left, int32_t right) {
    uint64_t key_hi = ((uint64_t)(uint32_t)left << 44) | ((uint64_t)(uint32_t)right << 24);
    for (uint64_t h = bpe_mix64(key_hi) & mt->mask;; h = (h + 1u) & mt->mask) {
        uint64_t v = mt->cmerges[h];
        if ((v & 0xFFFFFFFFFF000000ULL) == key_hi) return (int32_t)(v & 0xFFFFFFULL);
        if (v == UINT64_MAX) return INT32_MAX;
    }
}
static inline int bpe_merge_before(bpe_queued_merge_t a, bpe_queued_merge_t b) { return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos); }
static inline void bpe_heap_push(bpe_queued_merge_t *q, int64_t *qn, bpe_queued_merge_t x) {
    int64_t i = (*qn)++;
    for (int64_t p; i > 0 && bpe_merge_before(x, q[p = (i - 1) >> 1]); i = p) q[i] = q[p];
    q[i] = x;
}
static inline bpe_queued_merge_t bpe_heap_pop(bpe_queued_merge_t *q, int64_t *qn) {
    bpe_queued_merge_t top = q[0], last = q[--(*qn)]; int64_t n = *qn, i = 0;
    for (int64_t c; (c = (i << 1) + 1) < n; i = c) {
        if (c + 1 < n && bpe_merge_before(q[c + 1], q[c])) c++;
        if (!bpe_merge_before(q[c], last)) break;
        q[i] = q[c];
    }
    q[i] = last; return top;
}
static inline void bpe_try_push_merge(const bpe_merge_table_t *mt, bpe_queued_merge_t *q, int64_t *qn, int32_t pos, int32_t l, int32_t r) {
    int32_t rk = bpe_find_merge(mt, l, r);
    if (rk != INT32_MAX) bpe_heap_push(q, qn, (bpe_queued_merge_t){rk, pos, mt->merge_out[rk]});
}
static int bpe_grow(void **ptr, int64_t *cap, int64_t need, int64_t min_cap, size_t esz) {
    if (need <= *cap) return 0;
    int64_t c = *cap ? *cap : min_cap; while (c < need) c *= 2;
    void *nb = realloc(*ptr, (size_t)c * esz); if (!nb) return -1;
    *ptr = nb; *cap = c; return 0;
}
static int bpe_merge_core(const bpe_merge_table_t *mt, bpe_merge_scratch_t *sc, bpe_row_sink_t *sink,
                          const int32_t *byte_ids, const int32_t *init_syms, const uint8_t *p, int64_t n, int32_t linear_max,
                          int32_t *cap_toks, int32_t cap_max, int32_t *cap_ntok) {
    if (n <= 0) { if (cap_ntok) *cap_ntok = 0; return 0; }
    if (n == 1) {
        int32_t id = init_syms ? init_syms[0] : byte_ids[p[0]];
        if (cap_ntok) { if (cap_max >= 1) cap_toks[0] = id; *cap_ntok = 1; }
        return bpe_sink_push1(sink, id);
    }
    if (__builtin_expect(n <= linear_max, 1)) {
        int32_t syms[64], ranks[64], len = (int32_t)n;
        if (init_syms) memcpy(syms, init_syms, (size_t)len * 4u);
        else for (int32_t i = 0; i < len; i++) syms[i] = byte_ids[p[i]];
        for (int32_t i = 0; i + 1 < len; i++) ranks[i] = bpe_find_merge(mt, syms[i], syms[i + 1]);
        while (len > 1) {
            int32_t best_r = INT32_MAX, best_i = -1;
            for (int32_t i = 0; i + 1 < len; i++) if (ranks[i] < best_r) { best_r = ranks[i]; best_i = i; }
            if (best_i < 0) break;
            syms[best_i] = mt->merge_out[best_r]; len--;
            for (int32_t k = best_i + 1; k < len; k++) syms[k] = syms[k + 1];
            for (int32_t k = best_i + 1; k + 1 < len; k++) ranks[k] = ranks[k + 1];
            if (best_i > 0) ranks[best_i - 1] = bpe_find_merge(mt, syms[best_i - 1], syms[best_i]);
            if (best_i + 1 < len) ranks[best_i] = bpe_find_merge(mt, syms[best_i], syms[best_i + 1]);
        }
        if (cap_ntok) { for (int32_t i = 0; i < (len < cap_max ? len : cap_max); i++) cap_toks[i] = syms[i]; *cap_ntok = len; }
        if (len <= 3) return bpe_sink_push_small(sink, syms, len);
        for (int32_t i = 0; i < len; i++) if (bpe_sink_push1(sink, syms[i]) != 0) return -1;
        return 0;
    }
    bpe_symbol_t s_stk[BPE_STACK_MERGE_MAX], *s = s_stk;
    bpe_queued_merge_t q_stk[3 * BPE_STACK_MERGE_MAX], *q = q_stk;
    if (n > BPE_STACK_MERGE_MAX) {
        if (bpe_grow((void **)&sc->symbols, &sc->symbols_cap, n, 256, sizeof(*s)) ||
            bpe_grow((void **)&sc->queue, &sc->queue_cap, 3 * n, 1024, sizeof(*q))) { sink->err = BPE_ERR_NOMEM; return -1; }
        s = sc->symbols; q = sc->queue;
    }
    for (int64_t i = 0; i < n; i++) s[i] = (bpe_symbol_t){init_syms ? init_syms[i] : byte_ids[p[i]], (int32_t)(i - 1), i + 1 < n ? (int32_t)(i + 1) : -1, 1};
    int64_t qn = 0;
    for (int64_t i = 0; i + 1 < n; i++) bpe_try_push_merge(mt, q, &qn, (int32_t)i, s[i].id, s[i + 1].id);
    while (qn > 0) {
        bpe_queued_merge_t top = bpe_heap_pop(q, &qn); bpe_symbol_t *cur = &s[top.pos];
        if (!cur->len || cur->next == -1) continue;
        bpe_symbol_t *right = &s[cur->next]; int32_t rk = bpe_find_merge(mt, cur->id, right->id);
        if (rk == INT32_MAX || mt->merge_out[rk] != top.merged) continue;
        cur->id = top.merged; cur->len += right->len; cur->next = right->next; right->len = 0;
        if (cur->next != -1) s[cur->next].prev = top.pos;
        if (cur->prev != -1) bpe_try_push_merge(mt, q, &qn, cur->prev, s[cur->prev].id, cur->id);
        if (cur->next != -1) bpe_try_push_merge(mt, q, &qn, top.pos, cur->id, s[cur->next].id);
    }
    int32_t ntok = 0;
    for (int32_t idx = 0; idx != -1; idx = s[idx].next) {
        if (cap_ntok) { if (ntok < cap_max) cap_toks[ntok] = s[idx].id; if (ntok <= cap_max) ntok++; }
        if (bpe_sink_push1(sink, s[idx].id) != 0) return -1;
    }
    if (cap_ntok) *cap_ntok = ntok;
    return 0;
}
static inline int bpe_is_self_bytes(const bpe_merge_table_t *mt, bpe_merge_scratch_t *sc, const int32_t *byte_ids, const uint8_t *p, int64_t n, int32_t want_id, int32_t linear_max) {
    int32_t out_buf[2]; bpe_row_sink_t sink = {out_buf, 2, 0, 0, 0, 2, 1, BPE_OK};
    if (bpe_merge_core(mt, sc, &sink, byte_ids, NULL, p, n, linear_max, NULL, 0, NULL) != 0) return sink.err;
    return sink.uncut_len == 1 && out_buf[0] == want_id;
}
#endif

#ifdef BPE_RT_NEED_MODEL_BUILD
static int32_t bpe_detect_avx2(void) {
#if BPE_HAVE_X86_SIMD
    __builtin_cpu_init(); return __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    return 0;
#endif
}
static void bpe_merge_table_free(bpe_merge_table_t *mt) { free(mt->cmerges); free(mt->merge_out); memset(mt, 0, sizeof(*mt)); }
static int bpe_merge_table_build(bpe_merge_table_t *mt, const int32_t *ml, const int32_t *mr, const int32_t *mo, int64_t nm, int64_t max_id, int *has_dup_out) {
    uint64_t mcap = (max_id > BPE_COMPACT_MAX_ID || nm > BPE_COMPACT_MAX_RK) ? 0 : bpe_pow2_for_load75((uint64_t)nm);
    if (!mcap) return -1;
    mt->mask = mcap - 1u; mt->cmerges = (uint64_t *)malloc(mcap * 8u); mt->merge_out = nm > 0 ? (int32_t *)malloc((size_t)nm * 4u) : NULL;
    if (!mt->cmerges || (nm > 0 && !mt->merge_out)) { bpe_merge_table_free(mt); return -1; }
    memset(mt->cmerges, 0xff, mcap * 8u);
    if (nm > 0) memcpy(mt->merge_out, mo, (size_t)nm * 4u);
    int has_dup = 0;
    for (int64_t r = 0; r < nm; r++) {
        uint64_t key_hi = ((uint64_t)(uint32_t)ml[r] << 44) | ((uint64_t)(uint32_t)mr[r] << 24), h = bpe_mix64(key_hi) & mt->mask;
        while (mt->cmerges[h] != UINT64_MAX && (mt->cmerges[h] & 0xFFFFFFFFFF000000ULL) != key_hi) h = (h + 1u) & mt->mask;
        if (mt->cmerges[h] != UINT64_MAX) has_dup = 1;
        mt->cmerges[h] = key_hi | (uint64_t)(uint32_t)r;
    }
    if (has_dup_out) *has_dup_out = has_dup;
    return 0;
}
static void bpe_added_free(bpe_added_t *ad) { free(ad->bytes); free(ad->entries); free(ad->trie_nodes); free(ad->trie_edges); memset(ad, 0, sizeof(*ad)); }
static int bpe_cmp_added_desc_len(const void *pa, const void *pb) {
    const bpe_added_entry_t *a = (const bpe_added_entry_t *)pa, *b = (const bpe_added_entry_t *)pb;
    return b->len != a->len ? (b->len > a->len ? 1 : -1) : (a->id < b->id ? -1 : a->id > b->id);
}
static int bpe_added_build_trie(bpe_added_t *ad) {
    typedef struct { int32_t match_id; uint8_t match_flags; uint32_t first_edge; uint16_t edge_count; } bn_t;
    typedef struct { uint8_t ch; uint32_t next_node, sibling; } be_t;
    uint64_t total = 0;
    for (int32_t a = 0; a < ad->n_added; a++) if (ad->entries[a].len > 0) total += (uint64_t)ad->entries[a].len;
    if (total + 1u > (uint64_t)UINT32_MAX - 1u) return -1;
    bn_t *bn = (bn_t *)malloc((size_t)(total + 1u) * sizeof(*bn));
    be_t *be = (be_t *)malloc((size_t)(total ? total : 1u) * sizeof(*be));
    if (!bn || !be) { free(bn); free(be); return -1; }
    uint32_t nn = 1u, ne = 0u; bn[0] = (bn_t){-1, 0, UINT32_MAX, 0};
    for (int32_t a = 0; a < ad->n_added; a++) {
        int32_t alen = ad->entries[a].len; if (alen <= 0) continue;
        const uint8_t *s = ad->bytes + ad->entries[a].offset; uint32_t cur = 0u;
        for (int32_t k = 0; k < alen; k++) {
            uint8_t ch = s[k]; uint32_t found = UINT32_MAX;
            for (uint32_t ei = bn[cur].first_edge; ei != UINT32_MAX; ei = be[ei].sibling) if (be[ei].ch == ch) { found = be[ei].next_node; break; }
            if (found == UINT32_MAX) {
                if (bn[cur].edge_count == UINT16_MAX) { free(bn); free(be); return -1; }
                uint32_t nid = nn++, eid = ne++;
                bn[nid] = (bn_t){-1, 0, UINT32_MAX, 0}; be[eid] = (be_t){ch, nid, bn[cur].first_edge};
                bn[cur].first_edge = eid; bn[cur].edge_count++; found = nid;
            }
            cur = found;
        }
        if (bn[cur].match_id < 0) { bn[cur].match_id = ad->entries[a].id; bn[cur].match_flags = ad->entries[a].flags; }
    }
    bpe_trie_node_t *nodes = (bpe_trie_node_t *)malloc((size_t)nn * sizeof(*nodes));
    bpe_trie_edge_t *edges = (bpe_trie_edge_t *)malloc((size_t)(ne ? ne : 1u) * sizeof(*edges));
    if (!nodes || !edges) { free(bn); free(be); free(nodes); free(edges); return -1; }
    for (uint32_t u = 0, cursor = 0; u < nn; u++) {
        uint32_t start = cursor; uint16_t cnt = bn[u].edge_count;
        for (uint32_t ei = bn[u].first_edge; ei != UINT32_MAX; ei = be[ei].sibling) edges[cursor++] = (bpe_trie_edge_t){be[ei].ch, {0, 0, 0}, be[ei].next_node};
        for (uint32_t i = 1u; i < cnt; i++) {
            bpe_trie_edge_t key = edges[start + i]; uint32_t j = i;
            while (j > 0u && edges[start + j - 1u].ch > key.ch) { edges[start + j] = edges[start + j - 1u]; j--; }
            edges[start + j] = key;
        }
        nodes[u] = (bpe_trie_node_t){bn[u].match_id, start, cnt, bn[u].match_flags, 0};
    }
    free(bn); free(be); ad->trie_nodes = nodes; ad->trie_edges = edges; ad->trie_n_nodes = nn; ad->trie_n_edges = ne; return 0;
}
static int bpe_added_init(bpe_added_t *ad, const uint8_t *bytes, const int32_t *offsets, const int32_t *ids,
                          const uint8_t *flags, int32_t n_added, int (*inline_ok)(const uint8_t *, int32_t, const void *), const void *ctx) {
    ad->single_first = -1;
    if (!n_added) { ad->mode = BPE_ADDED_MODE_NONE; return 0; }
    int32_t total = offsets[n_added];
    if (total < 0 || (total > 0 && !bytes)) return -1;
    ad->bytes = (uint8_t *)malloc((size_t)total + 1u); ad->entries = (bpe_added_entry_t *)calloc((size_t)n_added, sizeof(*ad->entries));
    if (!ad->bytes || !ad->entries) { bpe_added_free(ad); return -1; }
    if (total > 0) memcpy(ad->bytes, bytes, (size_t)total);
    ad->bytes[total] = 0; ad->n_added = n_added;
    int all_inline = 1, distinct = 0;
    for (int32_t a = 0; a < n_added; a++) {
        int32_t off = offsets[a], end = offsets[a + 1], alen = end - off;
        if (off < 0 || end < off || end > total) { bpe_added_free(ad); return -1; }
        uint8_t fl = flags ? flags[a] : 0u;
        ad->entries[a] = (bpe_added_entry_t){off, alen, ids[a], fl};
        if (fl & BPE_ADDED_FLAG_NORMALIZED) ad->has_normalized = 1;
        if (!alen) continue;
        uint8_t first = ad->bytes[off];
        if (!ad->first[first]) { ad->first[first] = 1; if (distinct < 2) { ad->trig[distinct] = first; } distinct++; ad->single_first = distinct == 1 ? (int32_t)first : -1; }
        if ((fl & BPE_ADDED_COMPLEX_FLAGS) || !inline_ok(ad->bytes + off, alen, ctx)) all_inline = 0;
    }
    ad->n_triggers = distinct; qsort(ad->entries, (size_t)n_added, sizeof(*ad->entries), bpe_cmp_added_desc_len);
    ad->mode = (all_inline && distinct) ? (bpe_added_build_trie(ad) == 0 ? BPE_ADDED_MODE_INLINE : BPE_ADDED_MODE_FALLBACK)
                                        : ((!distinct && !ad->has_normalized) ? BPE_ADDED_MODE_NONE : BPE_ADDED_MODE_FALLBACK);
    return 0;
}
#endif

#ifdef BPE_RT_NEED_VOCAB_BUILD
typedef int (*bpe_verify_self_fn)(const void *, bpe_merge_scratch_t *, const uint8_t *, int64_t, int32_t);
typedef struct { const void *ctx; bpe_verify_self_fn verify; const uint8_t *tokens; const int64_t *offsets; const int32_t *ids; uint8_t *is_self; int64_t start, end; int32_t err; } bpe_self_task_t;
static void *bpe_verify_self_worker(void *arg) {
    bpe_self_task_t *t = (bpe_self_task_t *)arg; bpe_merge_scratch_t sc = {0};
    for (int64_t k = t->start; k < t->end; k++) {
        int64_t off = t->offsets[k], len = t->offsets[k + 1] - off;
        if (len < 2 || len > BPE_VOCAB_MAX_KEY_LEN) continue;
        int rc = t->verify(t->ctx, &sc, t->tokens + off, len, t->ids[k]);
        if (rc < 0) { t->err = rc; break; }
        t->is_self[k] = (uint8_t)rc;
    }
    free(sc.symbols); free(sc.queue); return NULL;
}
static int64_t bpe_vocab_build(bpe_vocab_t *v, const void *ctx, bpe_verify_self_fn verify, int ignore_merges,
                               const uint8_t *tokens, const int64_t *offsets, const int32_t *ids, int64_t n_tokens, int32_t n_threads) {
    if (n_tokens < 0 || (n_tokens > 0 && (!tokens || !offsets || !ids))) return BPE_ERR_ARGS;
    for (int64_t k = 0; k < n_tokens; k++) if (offsets[k + 1] - offsets[k] < 0) return BPE_ERR_ARGS;
    uint8_t *is_self = NULL;
    if (!ignore_merges) {
        if (!(is_self = (uint8_t *)calloc(n_tokens > 0 ? (size_t)n_tokens : 1u, 1))) return BPE_ERR_NOMEM;
        int32_t ut = n_threads < 1 ? 1 : (n_threads > 64 ? 64 : n_threads);
        if ((int64_t)ut > n_tokens / 1024 + 1) ut = (int32_t)(n_tokens / 1024 + 1);
        pthread_t ths[64]; uint8_t st[64] = {0}; bpe_self_task_t ts[64]; int64_t chunk = (n_tokens + ut - 1) / ut;
        for (int32_t t = 0; t < ut; t++) {
            int64_t s = (int64_t)t * chunk, e = s + chunk;
            ts[t] = (bpe_self_task_t){ctx, verify, tokens, offsets, ids, is_self, s > n_tokens ? n_tokens : s, e > n_tokens ? n_tokens : e, BPE_OK};
            if (t > 0 && !(st[t] = pthread_create(&ths[t], NULL, bpe_verify_self_worker, &ts[t]) == 0)) bpe_verify_self_worker(&ts[t]);
        }
        bpe_verify_self_worker(&ts[0]);
        int32_t err = BPE_OK;
        for (int32_t t = 0; t < ut; t++) {
            if (t > 0 && st[t]) pthread_join(ths[t], NULL);
            if (ts[t].err != BPE_OK && err == BPE_OK) err = ts[t].err;
        }
        if (err != BPE_OK) { free(is_self); return err; }
    }
    uint64_t n_self = 0, max_arena = 0;
    for (int64_t k = 0; k < n_tokens; k++) {
        int64_t len = offsets[k + 1] - offsets[k];
        if (len >= 2 && len <= BPE_VOCAB_MAX_KEY_LEN && (ignore_merges || is_self[k])) { n_self++; if (len > BPE_L1_KEY_MAX) max_arena += (uint64_t)len; }
    }
    uint64_t vcap = max_arena > (uint64_t)UINT32_MAX ? 0 : bpe_pow2_for_load75(n_self);
    bpe_vocab_slot_t *vtbl = vcap ? (bpe_vocab_slot_t *)calloc(vcap, sizeof(*vtbl)) : NULL;
    uint8_t *arena = vcap ? (uint8_t *)calloc((size_t)(max_arena + 16u), 1) : NULL;
    if (!vtbl || !arena) { free(vtbl); free(arena); free(is_self); return BPE_ERR_NOMEM; }
    const uint8_t *tok_end = n_tokens > 0 ? (tokens + offsets[n_tokens]) : tokens;
    uint64_t vmask = vcap - 1u, arena_used = 0; int64_t stored = 0;
    for (int64_t k = 0; k < n_tokens; k++) {
        int64_t off = offsets[k], len = offsets[k + 1] - off;
        if (len < 2 || len > BPE_VOCAB_MAX_KEY_LEN || (!ignore_merges && !is_self[k])) continue;
        const uint8_t *p = tokens + off;
        if (len <= BPE_L1_KEY_MAX) {
            uint64_t key = bpe_load_key8(p, len, tok_end), h = bpe_hash_u64(key, (uint32_t)len);
            for (uint64_t s = h & vmask;; s = (s + 1u) & vmask) {
                if (!vtbl[s].meta) { vtbl[s] = (bpe_vocab_slot_t){.u.inline_bytes = key, .id = (uint32_t)ids[k], .meta = (uint32_t)len}; stored++; break; }
                if (vtbl[s].meta == (uint32_t)len && vtbl[s].u.inline_bytes == key) break;
            }
        } else {
            uint64_t h = len <= 16 ? bpe_hash_u128(bpe_load_key8(p, 8, tok_end), bpe_load_key8(p + 8, len - 8, tok_end), (uint32_t)len) : bpe_hash_bytes_long(p, len);
            uint32_t h32 = (uint32_t)(h >> 32);
            for (uint64_t s = h & vmask;; s = (s + 1u) & vmask) {
                if (!vtbl[s].meta) {
                    uint32_t aoff = (uint32_t)arena_used; memcpy(arena + aoff, p, (size_t)len); arena_used += (uint64_t)len;
                    vtbl[s] = (bpe_vocab_slot_t){.u.ext = {aoff, h32}, .id = (uint32_t)ids[k], .meta = (uint32_t)len}; stored++; break;
                }
                if (vtbl[s].meta == (uint32_t)len && vtbl[s].u.ext.hash32 == h32 && memcmp(arena + vtbl[s].u.ext.arena_off, p, (size_t)len) == 0) break;
            }
        }
    }
    free(is_self); free(v->slots); free(v->arena); v->slots = vtbl; v->mask = vmask; v->arena = arena; v->arena_size = arena_used; return stored;
}
#endif

#ifdef BPE_RT_NEED_DISPATCH
static int bpe_added_holds_fallback(const bpe_added_t *ad, const uint8_t *t, int64_t n) {
    if (ad->has_normalized) return 1;
    if (!ad->n_added) return 0;
    for (int64_t i = 0; i < n; i++) {
        if (ad->single_first >= 0) { const uint8_t *hit = (const uint8_t *)memchr(t + i, ad->single_first, (size_t)(n - i)); if (!hit) return 0; i = hit - t; }
        else if (!ad->first[t[i]]) continue;
        for (int32_t a = 0; a < ad->n_added; a++) {
            int32_t alen = ad->entries[a].len;
            if (alen > 0 && alen <= n - i && memcmp(t + i, ad->bytes + ad->entries[a].offset, (size_t)alen) == 0) return 1;
        }
    }
    return 0;
}
typedef int (*bpe_row_encode_fn)(const void *, void *, bpe_row_sink_t *, const uint8_t *, int64_t, const bpe_encode_opts_t *, uint8_t *);
typedef void *(*bpe_worker_new_fn)(void *);
typedef void (*bpe_worker_del_fn)(void *);
static int32_t bpe_run_range(const void *model, const bpe_added_t *ad, void *worker, bpe_row_encode_fn encode_row,
                             const bpe_str_t *rows, const bpe_encode_opts_t *opts, bpe_chunk_out_t *out) {
    if (!model || !worker || !opts || !out || out->row_begin < 0 || out->row_end < out->row_begin || out->ids_cap < 0 ||
        out->fallback_cap < 0 || opts->n_eos < 0 || (opts->n_eos > 0 && !opts->eos)) { if (out) out->status = BPE_ERR_ARGS; return BPE_ERR_ARGS; }
    int64_t n_rows = out->row_end - out->row_begin;
    if ((n_rows > 0 && (!rows || !out->offsets)) || (out->ids_cap > 0 && !out->ids) || (out->fallback_cap > 0 && !out->fallback_rows)) { out->status = BPE_ERR_ARGS; return BPE_ERR_ARGS; }
    out->ids_len = out->n_fallback = out->n_empty = out->rows_done = out->longest_uncut = 0; out->has_invalid_utf8 = 0; out->status = BPE_OK;
    if (out->offsets) out->offsets[0] = 0;
    int64_t safe_cap = out->ids_cap < (int64_t)INT32_MAX ? out->ids_cap : (int64_t)INT32_MAX;
    for (int64_t k = 0; k < n_rows; k++) {
        int64_t r = out->row_begin + k, len = rows[r].len; const uint8_t *ptr = rows[r].ptr;
        if (len <= 0 || !ptr) { out->n_empty++; out->offsets[k + 1] = (int32_t)out->ids_len; out->rows_done = k + 1; continue; }
        uint8_t fb = BPE_FB_NONE;
        bpe_row_sink_t sink = {out->ids, safe_cap, out->ids_len, out->ids_len, 0, opts->cap, opts->has_cap, BPE_OK};
        int rc = (__builtin_expect(ad->mode == BPE_ADDED_MODE_FALLBACK, 0) && bpe_added_holds_fallback(ad, ptr, len))
               ? (fb = BPE_FB_ADDED_TOKEN, 1) : encode_row(model, worker, &sink, ptr, len, opts, &fb);
        if (__builtin_expect(rc < 0, 0)) { out->status = sink.err ? sink.err : BPE_ERR_NOMEM; return out->status; }
        if (__builtin_expect(rc > 0, 0)) {
            if (fb == BPE_FB_INVALID_UTF8) out->has_invalid_utf8 = 1;
            if (out->n_fallback >= out->fallback_cap) { out->status = BPE_ERR_FALLBACK_CAP; return out->status; }
            out->fallback_rows[out->n_fallback] = r;
            if (out->fallback_reasons) out->fallback_reasons[out->n_fallback] = fb;
            out->n_fallback++; out->offsets[k + 1] = (int32_t)out->ids_len; out->rows_done = k + 1; continue;
        }
        if (sink.uncut_len > out->longest_uncut) out->longest_uncut = sink.uncut_len;
        int64_t kept = !opts->has_cap ? sink.uncut_len : opts->cap >= 0 ? (sink.uncut_len < opts->cap ? sink.uncut_len : opts->cap) : (sink.uncut_len + opts->cap > 0 ? sink.uncut_len + opts->cap : 0);
        int64_t fp = sink.row_start + kept;
        if (opts->n_eos > 0) {
            if (__builtin_expect(fp + opts->n_eos > safe_cap, 0)) { out->status = BPE_ERR_OVERFLOW; return out->status; }
            memcpy(out->ids + fp, opts->eos, (size_t)opts->n_eos * 4u); fp += opts->n_eos;
        }
        if (fp == sink.row_start) out->n_empty++;
        out->ids_len = fp; out->offsets[k + 1] = (int32_t)fp; out->rows_done = k + 1;
    }
    return BPE_OK;
}
typedef struct {
    const void *model; const bpe_added_t *ad; void *shared_ctx;
    bpe_row_encode_fn encode_row; bpe_worker_new_fn worker_new; bpe_worker_del_fn worker_del;
    const bpe_str_t *rows; const bpe_encode_opts_t *opts; bpe_chunk_out_t *chunks;
    int32_t n_chunks; atomic_int next_chunk, alloc_err;
} bpe_pool_ctx_t;
static void *bpe_pool_worker_main(void *arg) {
    bpe_pool_ctx_t *ctx = (bpe_pool_ctx_t *)arg; void *w = ctx->worker_new(ctx->shared_ctx);
    if (!w) { atomic_store_explicit(&ctx->alloc_err, BPE_ERR_NOMEM, memory_order_relaxed); return NULL; }
    for (int32_t idx; (idx = atomic_fetch_add_explicit(&ctx->next_chunk, 1, memory_order_relaxed)) < ctx->n_chunks;)
        bpe_run_range(ctx->model, ctx->ad, w, ctx->encode_row, ctx->rows, ctx->opts, &ctx->chunks[idx]);
    ctx->worker_del(w); return NULL;
}
static int32_t bpe_run_chunks(const void *model, const bpe_added_t *ad, void *shared_ctx,
                              bpe_row_encode_fn encode_row, bpe_worker_new_fn worker_new, bpe_worker_del_fn worker_del,
                              int32_t n_threads, const bpe_str_t *rows, const bpe_encode_opts_t *opts, bpe_chunk_out_t *chunks, int32_t n_chunks) {
    if (!model || !opts || n_threads < 1 || n_chunks < 0 || (n_chunks > 0 && !chunks)) return BPE_ERR_ARGS;
    if (!n_chunks) return BPE_OK;
    int32_t active = n_threads < n_chunks ? n_threads : n_chunks;
    if (active > 64) active = 64;
    bpe_pool_ctx_t ctx = {.model = model, .ad = ad, .shared_ctx = shared_ctx, .encode_row = encode_row,
                          .worker_new = worker_new, .worker_del = worker_del, .rows = rows, .opts = opts, .chunks = chunks, .n_chunks = n_chunks};
    atomic_init(&ctx.next_chunk, 0); atomic_init(&ctx.alloc_err, BPE_OK);
    pthread_t ths[64]; uint8_t st[64] = {0};
    for (int32_t t = 1; t < active; t++) st[t] = pthread_create(&ths[t], NULL, bpe_pool_worker_main, &ctx) == 0;
    bpe_pool_worker_main(&ctx);
    for (int32_t t = 1; t < active; t++) if (st[t]) pthread_join(ths[t], NULL);
    int32_t aerr = atomic_load_explicit(&ctx.alloc_err, memory_order_relaxed);
    if (aerr != BPE_OK) return aerr;
    for (int32_t c = 0; c < n_chunks; c++) if (chunks[c].status != BPE_OK) return chunks[c].status;
    return BPE_OK;
}
#endif
#endif /* HALO_BPE_RUNTIME_H */

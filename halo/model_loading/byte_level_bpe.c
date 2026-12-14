/* byte_level_bpe.c — exact ByteLevel BPE encoder (Qwen2, O200K, Tekken) over Unicode 16.0.
 * Parallel units (BPE_UNITS 1..9): 1 dispatch+NFC, 2 model build, 3/4 Qwen2, 5/6/7 cased, 8 vocab, 9 merge+word cache. */
#define _POSIX_C_SOURCE 200809L
#ifndef BPE_FAMILY_QWEN2
#define BPE_FAMILY_QWEN2 1
#endif
#ifndef BPE_FAMILY_CASED
#define BPE_FAMILY_CASED 1
#endif
#ifndef BPE_FAMILY_O200K
#define BPE_FAMILY_O200K BPE_FAMILY_CASED
#endif
#ifndef BPE_FAMILY_TEKKEN
#define BPE_FAMILY_TEKKEN BPE_FAMILY_CASED
#endif
#define BPE_FAMILY_ANY_CASED (BPE_FAMILY_O200K || BPE_FAMILY_TEKKEN)
#ifndef BPE_UNITS
#define BPE_UNITS 0
#endif
#define BPE_UNIT_HOLDS(u) (BPE_UNITS == 0 || ((BPE_UNITS >> (u)) & 1))
#if BPE_UNITS == 0
#define BPE_CROSS_UNIT static
#else
#define BPE_CROSS_UNIT __attribute__((visibility("hidden")))
#endif
#if BPE_UNIT_HOLDS(1)
#define BPE_RT_NEED_SCAN
#define BPE_RT_NEED_DISPATCH
#define BPE_RT_NEED_ATOMIC
#endif
#if BPE_UNIT_HOLDS(2)
#define BPE_RT_NEED_MODEL_BUILD
#endif
#if BPE_UNIT_HOLDS(8)
#define BPE_RT_NEED_VOCAB_BUILD
#endif
#if BPE_UNIT_HOLDS(9)
#define BPE_RT_NEED_MERGE
#define BPE_RT_NEED_ATOMIC
#endif
#include "bpe_runtime.h"

enum {
    BPE_PATTERN_QWEN2 = 0, BPE_PATTERN_O200K = 1, BPE_PATTERN_TEKKEN = 2,
    BPE_CLS_OTHER = 0, BPE_CLS_LETTER = 1, BPE_CLS_NUMBER = 2, BPE_CLS_SPACE = 3, BPE_CLS_NEWLINE = 4,
    BPE_O_OTHER = 0, BPE_O_UPPER = 1, BPE_O_LOWER = 2, BPE_O_CASELESS = 3, BPE_O_MARK = 4, BPE_O_NUMBER = 5, BPE_O_SPACE = 6, BPE_O_NEWLINE = 7,
    BPE_CLS_MASK = 0x07, BPE_FLAG_NFC_UNSAFE = 0x80, BPE_U16_STAGE1_SIZE = 4352, BPE_NFC_CHECK_CLASS = 0x3F, BPE_NFC_CHECK_MAYBE = 0x40, BPE_NFC_CHECK_FAIL = 0x80,
    BPE_CUT_STOP = 8, BPE_SCAN_MERGE_MAX = 64, BPE_WORD_CACHE_BITS = 20, BPE_WORD_CACHE_PROBES = 8, BPE_WORD_MAX_LEN = 64, BPE_WORD_MAX_TOKS = 32, BPE_WORD_ARENA_BLOCK = 1 << 20,
};
typedef struct bpe_model {
    uint8_t ascii_class[128], nfc_mask; int32_t pattern, ignore_merges, use_avx2;
    uint8_t *u16_stage1, *u16_stage2, *nfc_stage1, *nfc_stage2;
    uint32_t u16_n_blocks, nfc_n_blocks, nfc_n_pairs, nfc_n_starters;
    uint64_t *nfc_pairs; uint32_t *nfc_starters; int32_t byte_ids[256];
    bpe_merge_table_t merges; bpe_vocab_t vocab; bpe_added_t added; uint8_t ascii_cut_class[2][256];
} bpe_model_t;
typedef struct bpe_word_entry { uint64_t hash; int32_t len, ntok, ids[]; } bpe_word_entry_t;
typedef struct bpe_word_arena { struct bpe_word_arena *all_next; size_t used; uint8_t data[]; } bpe_word_arena_t;
#if defined(BPE_RT_NEED_ATOMIC)
typedef struct { _Atomic(bpe_word_entry_t *) *slots; _Atomic(bpe_word_arena_t *) arenas; uint64_t mask; } bpe_word_cache_t;
#endif
typedef struct { bpe_l1_slot_t cache[BPE_L1_CACHE_SLOTS]; bpe_merge_scratch_t scratch; void *word_cache; bpe_word_arena_t *cur_arena; uint8_t row_nfc_mask; } bpe_worker_t;

void bpe_model_free(bpe_model_t *m);
BPE_CROSS_UNIT int bpe_merge_word_core(const bpe_model_t *, bpe_worker_t *, bpe_row_sink_t *, const uint8_t *, int64_t, int32_t *, int32_t *);
BPE_CROSS_UNIT int bpe_is_self_word(const void *, bpe_merge_scratch_t *, const uint8_t *, int64_t, int32_t);
BPE_CROSS_UNIT int bpe_emit_long_word_cached(const bpe_model_t *, bpe_worker_t *, bpe_row_sink_t *, const uint8_t *, int64_t, uint64_t);
#if BPE_FAMILY_QWEN2
BPE_CROSS_UNIT int bpe_lex_qwen2_ascii_plain(const bpe_model_t *, bpe_worker_t *, bpe_row_sink_t *, const uint8_t *, int64_t, uint8_t *);
BPE_CROSS_UNIT int bpe_lex_qwen2_unicode(const bpe_model_t *, bpe_worker_t *, bpe_row_sink_t *, const uint8_t *, int64_t, const bpe_encode_opts_t *, int, uint8_t *);
#endif
#if BPE_FAMILY_O200K
BPE_CROSS_UNIT int bpe_lex_o200k_ascii_plain(const bpe_model_t *, bpe_worker_t *, bpe_row_sink_t *, const uint8_t *, int64_t, uint8_t *);
BPE_CROSS_UNIT int bpe_lex_o200k_unicode(const bpe_model_t *, bpe_worker_t *, bpe_row_sink_t *, const uint8_t *, int64_t, const bpe_encode_opts_t *, int, uint8_t *);
#endif
#if BPE_FAMILY_TEKKEN
BPE_CROSS_UNIT int bpe_lex_tekken_ascii_plain(const bpe_model_t *, bpe_worker_t *, bpe_row_sink_t *, const uint8_t *, int64_t, uint8_t *);
BPE_CROSS_UNIT int bpe_lex_tekken_unicode(const bpe_model_t *, bpe_worker_t *, bpe_row_sink_t *, const uint8_t *, int64_t, const bpe_encode_opts_t *, int, uint8_t *);
#endif

#if BPE_UNIT_HOLDS(9)
BPE_CROSS_UNIT int bpe_merge_word_core(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *p, int64_t n, int32_t *ct, int32_t *cn) {
    return bpe_merge_core(&m->merges, &w->scratch, s, m->byte_ids, NULL, p, n, BPE_SCAN_MERGE_MAX, ct, BPE_L1_TOK_MAX, cn);
}
BPE_CROSS_UNIT int bpe_is_self_word(const void *ctx, bpe_merge_scratch_t *sc, const uint8_t *p, int64_t n, int32_t id) {
    const bpe_model_t *m = (const bpe_model_t *)ctx;
    return bpe_is_self_bytes(&m->merges, sc, m->byte_ids, p, n, id, BPE_SCAN_MERGE_MAX);
}
static inline int bpe_word_entry_holds(const bpe_word_entry_t *e, uint64_t h, const uint8_t *p, int64_t n) {
    return e->hash == h && e->len == (int32_t)n && memcmp((const uint8_t *)(e->ids + e->ntok), p, (size_t)n) == 0;
}
static void *bpe_word_arena_alloc(bpe_worker_t *w, bpe_word_cache_t *c, size_t size) {
    size = (size + 7u) & ~(size_t)7u; bpe_word_arena_t *a = w->cur_arena;
    if (!a || a->used + size > BPE_WORD_ARENA_BLOCK) {
        if (!(a = (bpe_word_arena_t *)malloc(sizeof(*a) + BPE_WORD_ARENA_BLOCK))) return NULL;
        a->used = 0; bpe_word_arena_t *head = atomic_load_explicit(&c->arenas, memory_order_relaxed);
        do { a->all_next = head; } while (!atomic_compare_exchange_weak_explicit(&c->arenas, &head, a, memory_order_release, memory_order_relaxed));
        w->cur_arena = a;
    }
    void *at = a->data + a->used; a->used += size; return at;
}
BPE_CROSS_UNIT int bpe_emit_long_word_cached(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *p, int64_t n, uint64_t h) {
    bpe_word_cache_t *c = (bpe_word_cache_t *)w->word_cache;
    for (int probe = 0; probe < BPE_WORD_CACHE_PROBES; probe++) {
        const bpe_word_entry_t *e = atomic_load_explicit(&c->slots[(h + (uint64_t)probe) & c->mask], memory_order_acquire);
        if (!e) break;
        if (bpe_word_entry_holds(e, h, p, n)) {
            for (int32_t i = 0; i < e->ntok; i++) if (bpe_sink_push1(sink, e->ids[i]) != 0) return -1;
            return 0;
        }
    }
    int64_t written = sink->write_pos, uncut = sink->uncut_len; int32_t ct[BPE_L1_TOK_MAX], cn = 0;
    if (bpe_merge_word_core(m, w, sink, p, n, ct, &cn) != 0) return -1;
    int64_t ntok = sink->uncut_len - uncut;
    if (sink->write_pos - written == ntok && ntok <= BPE_WORD_MAX_TOKS) {
        bpe_word_entry_t *e = (bpe_word_entry_t *)bpe_word_arena_alloc(w, c, sizeof(*e) + (size_t)ntok * 4u + (size_t)n);
        if (e) {
            e->hash = h; e->len = (int32_t)n; e->ntok = (int32_t)ntok;
            memcpy(e->ids, sink->ids + written, (size_t)ntok * 4u); memcpy((uint8_t *)(e->ids + ntok), p, (size_t)n);
            for (int probe = 0; probe < BPE_WORD_CACHE_PROBES; probe++) {
                bpe_word_entry_t *held = NULL;
                if (atomic_compare_exchange_strong_explicit(&c->slots[(h + (uint64_t)probe) & c->mask], &held, e, memory_order_release, memory_order_acquire)) break;
                if (bpe_word_entry_holds(held, h, p, n)) break;
            }
        }
    }
    return 0;
}
#endif

#if BPE_UNIT_HOLDS(3) || BPE_UNIT_HOLDS(4) || BPE_UNIT_HOLDS(5) || BPE_UNIT_HOLDS(6) || BPE_UNIT_HOLDS(7)
static inline int64_t bpe_ascii_letter_run_end(const uint8_t *t, int64_t j, int64_t n, uint8_t fold, uint8_t first) {
#if BPE_HAVE_X86_SIMD
    for (; j + 16 <= n; j += 16) {
        bpe_v16u v; memcpy(&v, t + j, 16);
        unsigned out = ~(unsigned)__builtin_ia32_pmovmskb128((bpe_v16c)(((v | fold) - first) < 26)) & 0xFFFFu;
        if (out) return j + __builtin_ctz(out);
    }
#endif
    while (j < n && (uint8_t)((t[j] | fold) - first) < 26) j++;
    return j;
}
static int bpe_emit_word_long(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *p, int64_t n, const uint8_t *row_end) {
    uint64_t h, k0 = 0, k1 = 0;
    if (n <= 16) { k0 = bpe_load_key8(p, 8, row_end); k1 = bpe_load_key8(p + 8, n - 8, row_end); h = bpe_hash_u128(k0, k1, (uint32_t)n); }
    else h = bpe_hash_bytes_long(p, n);
    if (n <= BPE_VOCAB_MAX_KEY_LEN) { int32_t id = bpe_vocab_find_ext(&m->vocab, k0, k1, h, p, n); if (id >= 0) return bpe_sink_push1(sink, id); }
    if (w->word_cache && n <= BPE_WORD_MAX_LEN) return bpe_emit_long_word_cached(m, w, sink, p, n, h);
    int32_t ct[BPE_L1_TOK_MAX], cn = 0;
    return bpe_merge_word_core(m, w, sink, p, n, ct, &cn);
}
static inline int bpe_emit_word(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *sink, const uint8_t *p, int64_t n, const uint8_t *row_end) {
    if (__builtin_expect(n == 1, 0)) return bpe_sink_push1(sink, m->byte_ids[p[0]]);
    if (__builtin_expect(n <= BPE_L1_KEY_MAX, 1)) {
        uint64_t key = bpe_load_key8(p, n, row_end), h = bpe_hash_u64(key, (uint32_t)n);
        bpe_l1_slot_t *l1 = &w->cache[h & BPE_L1_CACHE_MASK]; uint64_t payload = l1->payload;
        if (__builtin_expect(l1->packed_key == key && (payload & 0x0FULL) == (uint64_t)n, 1)) return bpe_l1_emit(sink, payload);
        int32_t id = bpe_vocab_find_le8(&m->vocab, key, h, (uint32_t)n);
        if (id >= 0) {
            if (bpe_l1_can_pack(1, &id)) { l1->packed_key = key; l1->payload = bpe_l1_pack((uint32_t)n, 1, &id); }
            return bpe_sink_push1(sink, id);
        }
        int32_t ct[BPE_L1_TOK_MAX], cn = 0;
        if (bpe_merge_word_core(m, w, sink, p, n, ct, &cn) != 0) return -1;
        if (bpe_l1_can_pack(cn, ct)) { l1->packed_key = key; l1->payload = bpe_l1_pack((uint32_t)n, cn, ct); }
        return 0;
    }
    return bpe_emit_word_long(m, w, sink, p, n, row_end);
}
static inline int64_t bpe_match_contraction_ascii(const uint8_t *t, int64_t pos, int64_t n) {
    if (pos + 1 >= n || t[pos] != '\'') return 0;
    uint8_t d1 = t[pos + 1] | 0x20u;
    if (d1 == 's' || d1 == 't' || d1 == 'm' || d1 == 'd') return 2;
    if (pos + 2 < n) { uint8_t d2 = t[pos + 2] | 0x20u; if ((d1 == 'r' && d2 == 'e') || (d1 == 'v' && d2 == 'e') || (d1 == 'l' && d2 == 'l')) return 3; }
    return 0;
}
static inline int64_t bpe_match_contraction_uni(const uint8_t *t, int64_t pos, int64_t n) {
    int64_t r = bpe_match_contraction_ascii(t, pos, n);
    return r ? r : ((pos + 2 < n && t[pos] == '\'' && t[pos + 1] == 0xC5u && t[pos + 2] == 0xBFu) ? 3 : 0);
}
static inline int64_t bpe_ascii_ws_end(const uint8_t *cls, const uint8_t *t, int64_t i, int64_t n, uint8_t sp, uint8_t nl) {
    int64_t last_nl = -1, j = i;
    while (j < n) { uint8_t kj = cls[t[j]]; if (kj == nl) last_nl = ++j; else if (kj == sp) j++; else break; }
    return (j < n && cls[t[j]] == BPE_CUT_STOP) ? -1 : (last_nl != -1 ? last_nl : ((j < n && j - 1 > i) ? j - 1 : j));
}
#if BPE_UNIT_HOLDS(4) || BPE_UNIT_HOLDS(6) || BPE_UNIT_HOLDS(7)
static inline uint8_t bpe_decode_utf8_cls(const bpe_model_t *m, uint8_t nm, const uint8_t *t, int64_t pos, int64_t n, int64_t *st, uint8_t *cls) {
    if (__builtin_expect(t[pos] < 0x80u, 1)) { *st = 1; *cls = m->ascii_class[t[pos]]; return BPE_FB_NONE; }
    uint32_t cp = 0; if (__builtin_expect(bpe_decode_utf8(t, pos, n, st, &cp) != 0, 0)) return BPE_FB_INVALID_UTF8;
    uint8_t e = m->u16_stage2[((uint32_t)m->u16_stage1[cp >> 8] << 8) | (cp & 0xFFu)];
    if (__builtin_expect((e & nm) != 0, 0)) return BPE_FB_NFC_UNSAFE;
    *cls = e & BPE_CLS_MASK; return BPE_FB_NONE;
}
static inline int bpe_try_added(const bpe_model_t *m, const bpe_encode_opts_t *o, int chk, const uint8_t *t, int64_t pos, int64_t n, int32_t *id, int64_t *ml) {
    if (__builtin_expect(!chk || !m->added.first[t[pos]], 1)) return 0;
    int64_t len = bpe_added_match_trie(&m->added, t + pos, n - pos, id);
    if (len <= 0) return 0;
    if (__builtin_expect(o->encode_special_tokens != 0, 0)) return -1;
    *ml = len; return 1;
}
static int bpe_uni_other_end(const bpe_model_t *m, uint8_t nm, const bpe_encode_opts_t *o, int chk, const uint8_t *t, int64_t j, int64_t n,
                             uint8_t other, int mark, int slash, int64_t *we, int64_t *ni, int32_t *tid, uint8_t *fb) {
    int64_t alen = 0;
    while (j < n) {
        int32_t aid = -1; int ar = bpe_try_added(m, o, chk, t, j, n, &aid, &alen);
        if (__builtin_expect(ar != 0, 0)) { if (ar < 0) { *fb = BPE_FB_ADDED_TOKEN; return 1; } *tid = aid; break; }
        int64_t st = 0; uint8_t kj = 0, err = bpe_decode_utf8_cls(m, nm, t, j, n, &st, &kj);
        if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb = err; return 1; }
        if (kj != other && (!mark || kj != BPE_O_MARK)) break;
        j += st;
    }
    if (!alen) while (j < n && (t[j] == '\r' || t[j] == '\n' || (slash && t[j] == '/'))) j++;
    *we = j; *ni = j + alen; return 0;
}
static int bpe_uni_ws_end(const bpe_model_t *m, uint8_t nm, const bpe_encode_opts_t *o, int chk, const uint8_t *t, int64_t i, int64_t step0,
                          uint8_t k0, int64_t n, uint8_t sp, uint8_t nl, int64_t *we, int64_t *ni, int32_t *tid, uint8_t *fb) {
    int64_t last_nl = k0 == nl ? i + step0 : -1, last_c = i, j = i + step0, wlen = 0; int32_t wid = -1;
    while (j < n) {
        int ar = bpe_try_added(m, o, chk, t, j, n, &wid, &wlen);
        if (__builtin_expect(ar != 0, 0)) { if (ar < 0) { *fb = BPE_FB_ADDED_TOKEN; return 1; } break; }
        int64_t st = 0; uint8_t kj = 0, err = bpe_decode_utf8_cls(m, nm, t, j, n, &st, &kj);
        if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb = err; return 1; }
        if (kj == nl) { last_c = j; j += st; last_nl = j; } else if (kj == sp) { last_c = j; j += st; } else break;
    }
    if (last_nl != -1) *we = *ni = last_nl;
    else if (wlen > 0) { *we = j; *tid = wid; *ni = j + wlen; }
    else { if (j < n && last_c > i) j = last_c; *we = *ni = j; }
    return 0;
}
#endif
static inline int bpe_emit_checked(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *t, int64_t i, int64_t we, const uint8_t *re, int32_t tid, uint8_t *fb) {
    if (__builtin_expect(we - i > BPE_MAX_WORD_SYMS, 0)) { *fb = BPE_FB_WORD_TOO_LONG; return 1; }
    if (bpe_emit_word(m, w, s, t + i, we - i, re) != 0) return -1;
    return (__builtin_expect(tid >= 0, 0) && bpe_sink_push1(s, tid) != 0) ? -1 : 0;
}
#endif

#if BPE_FAMILY_QWEN2
#if BPE_UNIT_HOLDS(3) || BPE_UNIT_HOLDS(4)
static inline int64_t bpe_qwen2_ascii_word_end(const uint8_t *cls, const uint8_t *t, int64_t i, int64_t n) {
    uint8_t c = t[i], k = cls[c]; int64_t j;
    if (i + 1 < n && cls[t[i + 1]] == BPE_CUT_STOP) return -1;
    if (c == '\'') {
        if (i + 2 < n && cls[t[i + 2]] == BPE_CUT_STOP) return -1;
        int64_t cl = bpe_match_contraction_ascii(t, i, n); if (cl > 0) return i + cl;
    }
    if (k == BPE_CLS_LETTER) j = bpe_ascii_letter_run_end(t, i + 1, n, 0x20, 'a');
    else if ((k == BPE_CLS_SPACE || k == BPE_CLS_OTHER) && i + 1 < n && cls[t[i + 1]] == BPE_CLS_LETTER) j = bpe_ascii_letter_run_end(t, i + 2, n, 0x20, 'a');
    else if (k == BPE_CLS_NUMBER) return i + 1;
    else if (k == BPE_CLS_OTHER || (c == ' ' && i + 1 < n && cls[t[i + 1]] == BPE_CLS_OTHER)) {
        j = k == BPE_CLS_OTHER ? i + 1 : i + 2;
        while (j < n && cls[t[j]] == BPE_CLS_OTHER) j++;
        while (j < n && cls[t[j]] == BPE_CLS_NEWLINE) j++;
    } else return bpe_ascii_ws_end(cls, t, i, n, BPE_CLS_SPACE, BPE_CLS_NEWLINE);
    return (j < n && cls[t[j]] == BPE_CUT_STOP) ? -1 : j;
}
#endif
#if BPE_UNIT_HOLDS(3)
BPE_CROSS_UNIT int bpe_lex_qwen2_ascii_plain(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *t, int64_t n, uint8_t *fb) {
    const uint8_t *cls = m->ascii_cut_class[0], *re = t + n;
    for (int64_t i = 0, j; i < n; i = j) {
        j = bpe_qwen2_ascii_word_end(cls, t, i, n);
        int rc = bpe_emit_checked(m, w, s, t, i, j, re, -1, fb); if (__builtin_expect(rc != 0, 0)) return rc;
    }
    return 0;
}
#endif
#if BPE_UNIT_HOLDS(4)
static inline int bpe_qwen2_letter_run(const bpe_model_t *m, uint8_t nm, const uint8_t *t, int64_t j, int64_t n, int64_t *end, uint8_t *fb) {
    for (int64_t st = 0; j < n; j += st) {
        uint8_t kj = 0, err = bpe_decode_utf8_cls(m, nm, t, j, n, &st, &kj);
        if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fb = err; return 1; }
        if (kj != BPE_CLS_LETTER) break;
    }
    *end = j; return 0;
}
BPE_CROSS_UNIT int bpe_lex_qwen2_unicode(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *t, int64_t n, const bpe_encode_opts_t *o, int chk, uint8_t *fb) {
    const uint8_t *re = t + n, *cls = m->ascii_cut_class[chk ? 1 : 0]; uint8_t nm = w->row_nfc_mask;
    for (int64_t i = 0; i < n;) {
        if (cls[t[i]] != BPE_CUT_STOP) {
            int64_t j = bpe_qwen2_ascii_word_end(cls, t, i, n);
            if (j >= 0) { int rc = bpe_emit_checked(m, w, s, t, i, j, re, -1, fb); if (__builtin_expect(rc != 0, 0)) return rc; i = j; continue; }
        }
        int32_t aid = -1, tid = -1; int64_t ml = 0, we = i, ni = i, st0 = 0; uint8_t k0 = 0, err;
        int ar = bpe_try_added(m, o, chk, t, i, n, &aid, &ml);
        if (__builtin_expect(ar != 0, 0)) { if (ar < 0) { *fb = BPE_FB_ADDED_TOKEN; return 1; } if (bpe_sink_push1(s, aid) != 0) return -1; i += ml; continue; }
        if (__builtin_expect((err = bpe_decode_utf8_cls(m, nm, t, i, n, &st0, &k0)) != BPE_FB_NONE, 0)) { *fb = err; return 1; }
        int64_t cl = t[i] == '\'' ? bpe_match_contraction_uni(t, i, n) : 0;
        if (cl > 0) we = ni = i + cl;
        else if (k0 == BPE_CLS_NUMBER) we = ni = i + st0;
        else if (k0 == BPE_CLS_LETTER) { if (bpe_qwen2_letter_run(m, nm, t, i + st0, n, &we, fb)) return 1; ni = we; }
        else if (k0 == BPE_CLS_SPACE || k0 == BPE_CLS_OTHER) {
            int64_t p1 = i + st0;
            if (p1 >= n) we = ni = p1;
            else if ((ar = bpe_try_added(m, o, chk, t, p1, n, &aid, &ml)) != 0) { if (ar < 0) { *fb = BPE_FB_ADDED_TOKEN; return 1; } we = p1; tid = aid; ni = p1 + ml; }
            else {
                int64_t st1 = 0; uint8_t k1 = 0;
                if (__builtin_expect((err = bpe_decode_utf8_cls(m, nm, t, p1, n, &st1, &k1)) != BPE_FB_NONE, 0)) { *fb = err; return 1; }
                if (k1 == BPE_CLS_LETTER) { if (bpe_qwen2_letter_run(m, nm, t, p1 + st1, n, &we, fb)) return 1; ni = we; }
                else if (k0 == BPE_CLS_OTHER || (t[i] == ' ' && k1 == BPE_CLS_OTHER)) { if (bpe_uni_other_end(m, nm, o, chk, t, k1 == BPE_CLS_OTHER ? p1 + st1 : p1, n, BPE_CLS_OTHER, 0, 0, &we, &ni, &tid, fb)) return 1; }
                else if (bpe_uni_ws_end(m, nm, o, chk, t, i, st0, k0, n, BPE_CLS_SPACE, BPE_CLS_NEWLINE, &we, &ni, &tid, fb)) return 1;
            }
        } else if (bpe_uni_ws_end(m, nm, o, chk, t, i, st0, k0, n, BPE_CLS_SPACE, BPE_CLS_NEWLINE, &we, &ni, &tid, fb)) return 1;
        int rc = bpe_emit_checked(m, w, s, t, i, we, re, tid, fb); if (__builtin_expect(rc != 0, 0)) return rc;
        i = ni;
    }
    return 0;
}
#endif
#endif

#if BPE_FAMILY_ANY_CASED
#if BPE_UNIT_HOLDS(5) || BPE_UNIT_HOLDS(6) || BPE_UNIT_HOLDS(7)
static inline int64_t bpe_cased_ascii_word_end(const uint8_t *cls, const uint8_t *t, int64_t i, int64_t n, int o200k) {
    uint8_t c = t[i], k = cls[c]; int64_t j;
    if (i + 1 < n && cls[t[i + 1]] == BPE_CUT_STOP) return -1;
    if (k == BPE_O_UPPER || k == BPE_O_LOWER || ((k == BPE_O_SPACE || k == BPE_O_OTHER) && i + 1 < n && (cls[t[i + 1]] == BPE_O_UPPER || cls[t[i + 1]] == BPE_O_LOWER))) {
        j = (k == BPE_O_UPPER || k == BPE_O_LOWER) ? i : i + 1;
        while (j < n && cls[t[j]] == BPE_O_UPPER) j++;
        j = bpe_ascii_letter_run_end(t, j, n, 0, 'a');
        if (j < n && cls[t[j]] == BPE_CUT_STOP) return -1;
        if (o200k && j < n && t[j] == '\'') {
            if ((j + 1 < n && cls[t[j + 1]] == BPE_CUT_STOP) || (j + 2 < n && cls[t[j + 2]] == BPE_CUT_STOP)) return -1;
            j += bpe_match_contraction_ascii(t, j, n);
        }
        return j;
    }
    if (k == BPE_O_NUMBER) {
        j = i + 1;
        if (o200k && j < n && cls[t[j]] == BPE_O_NUMBER) { j++; if (j < n && cls[t[j]] == BPE_CUT_STOP) return -1; if (j < n && cls[t[j]] == BPE_O_NUMBER) j++; }
        return j;
    }
    if (k == BPE_O_OTHER || (c == ' ' && i + 1 < n && cls[t[i + 1]] == BPE_O_OTHER)) {
        j = k == BPE_O_OTHER ? i + 1 : i + 2;
        while (j < n && cls[t[j]] == BPE_O_OTHER) j++;
        while (j < n && (cls[t[j]] == BPE_O_NEWLINE || t[j] == '/')) j++;
        return (j < n && cls[t[j]] == BPE_CUT_STOP) ? -1 : j;
    }
    return bpe_ascii_ws_end(cls, t, i, n, BPE_O_SPACE, BPE_O_NEWLINE);
}
#endif
#if BPE_UNIT_HOLDS(5)
static inline int bpe_lex_cased_ascii_impl(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *t, int64_t n, int o200k, uint8_t *fb) {
    const uint8_t *cls = m->ascii_cut_class[0], *re = t + n;
    for (int64_t i = 0, j; i < n; i = j) {
        j = bpe_cased_ascii_word_end(cls, t, i, n, o200k);
        int rc = bpe_emit_checked(m, w, s, t, i, j, re, -1, fb); if (__builtin_expect(rc != 0, 0)) return rc;
    }
    return 0;
}
#if BPE_FAMILY_O200K
BPE_CROSS_UNIT int bpe_lex_o200k_ascii_plain(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *t, int64_t n, uint8_t *fb) { return bpe_lex_cased_ascii_impl(m, w, s, t, n, 1, fb); }
#endif
#if BPE_FAMILY_TEKKEN
BPE_CROSS_UNIT int bpe_lex_tekken_ascii_plain(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *t, int64_t n, uint8_t *fb) { return bpe_lex_cased_ascii_impl(m, w, s, t, n, 0, fb); }
#endif
#endif
#if (BPE_FAMILY_O200K && BPE_UNIT_HOLDS(6)) || (BPE_FAMILY_TEKKEN && BPE_UNIT_HOLDS(7))
static int bpe_o200k_match_uw(const bpe_model_t *m, uint8_t nm, const uint8_t *t, int64_t start, int64_t n, int alt2, int o200k, int64_t *end, uint8_t *fberr) {
    int64_t j = start, last_uw = -1, step = 0; uint8_t kj = 0; int peek = 0;
    while (j < n) {
        uint8_t err = bpe_decode_utf8_cls(m, nm, t, j, n, &step, &kj);
        if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fberr = err; return -1; }
        if (kj == BPE_O_UPPER) j += step; else if (kj == BPE_O_CASELESS || kj == BPE_O_MARK) { j += step; last_uw = j; } else { peek = 1; break; }
    }
    if (peek && kj == BPE_O_LOWER) {
        for (j += step; j < n; j += step) {
            uint8_t err = bpe_decode_utf8_cls(m, nm, t, j, n, &step, &kj);
            if (__builtin_expect(err != BPE_FB_NONE, 0)) { *fberr = err; return -1; }
            if (kj != BPE_O_LOWER && kj != BPE_O_CASELESS && kj != BPE_O_MARK) break;
        }
        *end = j + (o200k ? bpe_match_contraction_uni(t, j, n) : 0); return 1;
    }
    int64_t at = last_uw != -1 ? last_uw : (alt2 && j > start ? j : -1);
    if (at >= 0) { *end = at + (o200k ? bpe_match_contraction_uni(t, at, n) : 0); return 1; }
    return 0;
}
static inline int bpe_lex_cased_unicode_impl(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *t, int64_t n, const bpe_encode_opts_t *o, int chk, int o200k, uint8_t *fb) {
    const uint8_t *re = t + n, *cls = m->ascii_cut_class[chk ? 1 : 0]; uint8_t nm = w->row_nfc_mask;
    for (int64_t i = 0; i < n;) {
        if (cls[t[i]] != BPE_CUT_STOP) {
            int64_t j = bpe_cased_ascii_word_end(cls, t, i, n, o200k);
            if (j >= 0) { int rc = bpe_emit_checked(m, w, s, t, i, j, re, -1, fb); if (__builtin_expect(rc != 0, 0)) return rc; i = j; continue; }
        }
        int32_t aid = -1, tid = -1; int64_t ml = 0, we = i, ni = i, st0 = 0; uint8_t k0 = 0, err;
        int ar = bpe_try_added(m, o, chk, t, i, n, &aid, &ml);
        if (__builtin_expect(ar != 0, 0)) { if (ar < 0) { *fb = BPE_FB_ADDED_TOKEN; return 1; } if (bpe_sink_push1(s, aid) != 0) return -1; i += ml; continue; }
        if (__builtin_expect((err = bpe_decode_utf8_cls(m, nm, t, i, n, &st0, &k0)) != BPE_FB_NONE, 0)) { *fb = err; return 1; }
        if (k0 == BPE_O_NUMBER) {
            int64_t j = i + st0;
            if (o200k) for (int c = 1; c < 3 && j < n; c++) {
                int64_t st = 0; uint8_t kj = 0;
                if (__builtin_expect((err = bpe_decode_utf8_cls(m, nm, t, j, n, &st, &kj)) != BPE_FB_NONE, 0)) { *fb = err; return 1; }
                if (kj != BPE_O_NUMBER) break;
                j += st;
            }
            we = ni = j;
        } else if (k0 == BPE_O_UPPER || k0 == BPE_O_LOWER || k0 == BPE_O_CASELESS) {
            if (bpe_o200k_match_uw(m, nm, t, i, n, 1, o200k, &we, &err) < 0) { *fb = err; return 1; }
            ni = we;
        } else if (k0 == BPE_O_MARK || k0 == BPE_O_SPACE || k0 == BPE_O_OTHER) {
            int64_t p1 = i + st0;
            if (p1 >= n) we = ni = p1;
            else if ((ar = bpe_try_added(m, o, chk, t, p1, n, &aid, &ml)) != 0) { if (ar < 0) { *fb = BPE_FB_ADDED_TOKEN; return 1; } we = p1; tid = aid; ni = p1 + ml; }
            else {
                int mrc = bpe_o200k_match_uw(m, nm, t, p1, n, k0 != BPE_O_MARK, o200k, &we, &err);
                if (__builtin_expect(mrc < 0, 0)) { *fb = err; return 1; }
                if (mrc > 0) ni = we;
                else if (k0 == BPE_O_MARK) we = ni = p1 + (o200k ? bpe_match_contraction_uni(t, p1, n) : 0);
                else {
                    int64_t st1 = 0; uint8_t k1 = 0;
                    if (__builtin_expect((err = bpe_decode_utf8_cls(m, nm, t, p1, n, &st1, &k1)) != BPE_FB_NONE, 0)) { *fb = err; return 1; }
                    if (k0 == BPE_O_OTHER || (t[i] == ' ' && k1 == BPE_O_OTHER)) {
                        if (bpe_uni_other_end(m, nm, o, chk, t, (k1 == BPE_O_OTHER || k1 == BPE_O_MARK) ? p1 + st1 : p1, n, BPE_O_OTHER, 1, 1, &we, &ni, &tid, fb)) return 1;
                    } else if (bpe_uni_ws_end(m, nm, o, chk, t, i, st0, k0, n, BPE_O_SPACE, BPE_O_NEWLINE, &we, &ni, &tid, fb)) return 1;
                }
            }
        } else if (bpe_uni_ws_end(m, nm, o, chk, t, i, st0, k0, n, BPE_O_SPACE, BPE_O_NEWLINE, &we, &ni, &tid, fb)) return 1;
        int rc = bpe_emit_checked(m, w, s, t, i, we, re, tid, fb); if (__builtin_expect(rc != 0, 0)) return rc;
        i = ni;
    }
    return 0;
}
#endif
#if BPE_FAMILY_O200K && BPE_UNIT_HOLDS(6)
BPE_CROSS_UNIT int bpe_lex_o200k_unicode(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *t, int64_t n, const bpe_encode_opts_t *o, int chk, uint8_t *fb) { return bpe_lex_cased_unicode_impl(m, w, s, t, n, o, chk, 1, fb); }
#endif
#if BPE_FAMILY_TEKKEN && BPE_UNIT_HOLDS(7)
BPE_CROSS_UNIT int bpe_lex_tekken_unicode(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *t, int64_t n, const bpe_encode_opts_t *o, int chk, uint8_t *fb) { return bpe_lex_cased_unicode_impl(m, w, s, t, n, o, chk, 0, fb); }
#endif
#endif

#if BPE_UNIT_HOLDS(1)
static int bpe_nfc_composes(const bpe_model_t *m, uint32_t st, uint32_t cp, uint8_t rk) {
    if ((st >= 0x1100u && st <= 0x1112u && cp >= 0x1161u && cp <= 0x1175u) ||
        (st >= 0xAC00u && st <= 0xD7A3u && (st - 0xAC00u) % 28u == 0 && cp >= 0x11A8u && cp <= 0x11C2u)) return 1;
    uint64_t key = ((uint64_t)st << 21) | cp; uint32_t lo = 0, hi = m->nfc_n_pairs;
    while (lo < hi) { uint32_t mid = lo + (hi - lo) / 2u; if (m->nfc_pairs[mid] < key) lo = mid + 1u; else hi = mid; }
    if (lo < m->nfc_n_pairs && m->nfc_pairs[lo] == key) return 1;
    lo = 0; hi = m->nfc_n_starters;
    while (lo < hi) { uint32_t mid = lo + (hi - lo) / 2u; if ((m->nfc_starters[mid] >> 8) < st) lo = mid + 1u; else hi = mid; }
    return lo < m->nfc_n_starters && (m->nfc_starters[lo] >> 8) == st && (m->nfc_starters[lo] & 0xFFu) > rk;
}
static int bpe_row_is_nfc(const bpe_model_t *m, const uint8_t *t, int64_t n) {
    uint8_t last = 0; uint32_t st = UINT32_MAX; int32_t between = -1;
    for (int64_t i = 0; i < n;) {
        int64_t len = 0; uint32_t cp = 0;
        if (t[i] < 0x80u) { last = 0; st = t[i++]; between = -1; continue; }
        if (bpe_decode_utf8(t, i, n, &len, &cp) != 0) return 0;
        uint8_t e = m->nfc_stage2[(size_t)m->nfc_stage1[cp >> 8] * 256u + (cp & 0xFFu)], rk = e & BPE_NFC_CHECK_CLASS;
        if ((e & BPE_NFC_CHECK_FAIL) || (rk && last > rk)) return 0;
        if ((e & BPE_NFC_CHECK_MAYBE) && st != UINT32_MAX && !(rk ? between >= (int32_t)rk : between != -1) && bpe_nfc_composes(m, st, cp, rk)) return 0;
        last = rk;
        if (!rk) { st = cp; between = -1; } else if ((int32_t)rk > between) between = rk;
        i += len;
    }
    return 1;
}
static int bpe_lex_row(const bpe_model_t *m, bpe_worker_t *w, bpe_row_sink_t *s, const uint8_t *p, int64_t n, const bpe_encode_opts_t *o, int ascii, int chk, uint8_t *fb) {
#if BPE_FAMILY_QWEN2
    if (m->pattern == BPE_PATTERN_QWEN2) return ascii ? bpe_lex_qwen2_ascii_plain(m, w, s, p, n, fb) : bpe_lex_qwen2_unicode(m, w, s, p, n, o, chk, fb);
#endif
#if BPE_FAMILY_O200K
    if (m->pattern == BPE_PATTERN_O200K) return ascii ? bpe_lex_o200k_ascii_plain(m, w, s, p, n, fb) : bpe_lex_o200k_unicode(m, w, s, p, n, o, chk, fb);
#endif
#if BPE_FAMILY_TEKKEN
    if (m->pattern == BPE_PATTERN_TEKKEN) return ascii ? bpe_lex_tekken_ascii_plain(m, w, s, p, n, fb) : bpe_lex_tekken_unicode(m, w, s, p, n, o, chk, fb);
#endif
    return -1;
}
static int bpe_encode_one_row(const void *mv, void *wv, bpe_row_sink_t *s, const uint8_t *p, int64_t n, const bpe_encode_opts_t *o, uint8_t *fb) {
    const bpe_model_t *m = (const bpe_model_t *)mv; bpe_worker_t *w = (bpe_worker_t *)wv;
    uint32_t scan = bpe_scan_dispatch(m->use_avx2, &m->added, p, n);
    int chk = (m->added.mode == BPE_ADDED_MODE_INLINE) && ((scan & BPE_SCAN_HAS_TRIGGER) != 0);
    int ascii = ((scan & BPE_SCAN_NON_ASCII) == 0) && !chk;
    w->row_nfc_mask = o->text_is_nfc ? 0u : m->nfc_mask;
    int rc = bpe_lex_row(m, w, s, p, n, o, ascii, chk, fb);
    if (__builtin_expect(rc > 0 && *fb == BPE_FB_NFC_UNSAFE && m->nfc_stage1 != NULL, 0) && bpe_row_is_nfc(m, p, n)) {
        s->write_pos = s->row_start; s->uncut_len = 0; s->err = BPE_OK; *fb = BPE_FB_NONE; w->row_nfc_mask = 0u;
        rc = bpe_lex_row(m, w, s, p, n, o, ascii, chk, fb);
    }
    return rc;
}
static void *bpe_worker_new(void *ctx) {
    void *ptr = NULL; if (posix_memalign(&ptr, 64, sizeof(bpe_worker_t)) != 0 || !ptr) return NULL;
    memset(ptr, 0, sizeof(bpe_worker_t)); ((bpe_worker_t *)ptr)->word_cache = ctx; return ptr;
}
static void bpe_worker_del(void *wv) { bpe_worker_t *w = (bpe_worker_t *)wv; free(w->scratch.symbols); free(w->scratch.queue); free(w); }
int32_t bpe_encode_chunks(const bpe_model_t *m, int32_t nt, const bpe_str_t *rows, const bpe_encode_opts_t *opts, bpe_chunk_out_t *chunks, int32_t nc) {
    if (!m || !opts || nt < 1 || nc < 0 || (nc > 0 && !chunks)) return BPE_ERR_ARGS;
    if (!nc) return BPE_OK;
    bpe_word_cache_t wc = {.slots = calloc((size_t)1 << BPE_WORD_CACHE_BITS, sizeof(*wc.slots)), .mask = ((uint64_t)1 << BPE_WORD_CACHE_BITS) - 1u};
    atomic_init(&wc.arenas, NULL);
    int32_t rc = bpe_run_chunks(m, &m->added, wc.slots ? &wc : NULL, bpe_encode_one_row, bpe_worker_new, bpe_worker_del, nt, rows, opts, chunks, nc);
    for (bpe_word_arena_t *a = atomic_load_explicit(&wc.arenas, memory_order_relaxed), *nx; a; a = nx) { nx = a->all_next; free(a); }
    free(wc.slots); return rc;
}
#endif

#if BPE_UNIT_HOLDS(2)
static inline uint8_t bpe_probe_u16_cls(const uint8_t *s1, const uint8_t *s2, uint32_t cp) { return s2[((uint32_t)s1[cp >> 8] << 8) | (cp & 0xFFu)] & BPE_CLS_MASK; }
static int bpe_added_ascii_other_ok(const uint8_t *s, int32_t len, const void *ctx) {
    const uint8_t *acls = (const uint8_t *)ctx;
    if (s[0] >= 0x80u || acls[s[0]] != 0u || s[0] == '\'' || s[0] == '/') return 0;
    for (int32_t j = 0; j < len; j++) if (s[j] >= 0x80u) return 0;
    return 1;
}
bpe_model_t *bpe_model_create_ex(const int32_t *byte_ids, const int32_t *ml, const int32_t *mr, const int32_t *mo, int64_t n_merges,
                                 const uint8_t *ab, const int32_t *ao, const int32_t *ai, const uint8_t *af, int32_t n_added,
                                 const uint8_t *s1, const uint8_t *s2, uint32_t n_blocks, int32_t has_nfc, int32_t pattern, int32_t ignore_merges) {
    if (!byte_ids || n_merges < 0 || n_added < 0 || !s1 || !s2 || !n_blocks ||
        (pattern != BPE_PATTERN_QWEN2 && pattern != BPE_PATTERN_O200K && pattern != BPE_PATTERN_TEKKEN) ||
        (pattern == BPE_PATTERN_QWEN2 ? !BPE_FAMILY_QWEN2 :
         pattern == BPE_PATTERN_O200K ? !BPE_FAMILY_O200K : !BPE_FAMILY_TEKKEN) ||
        (n_merges > 0 && (!ml || !mr || !mo)) || (n_added > 0 && (!ao || !ai))) return NULL;
    for (uint32_t i = 0; i < BPE_U16_STAGE1_SIZE; i++) if ((uint32_t)s1[i] >= n_blocks) return NULL;
    if (pattern == BPE_PATTERN_QWEN2) {
        if (bpe_probe_u16_cls(s1, s2, 'A') != BPE_CLS_LETTER || bpe_probe_u16_cls(s1, s2, 'a') != BPE_CLS_LETTER ||
            bpe_probe_u16_cls(s1, s2, '0') != BPE_CLS_NUMBER || bpe_probe_u16_cls(s1, s2, ' ') != BPE_CLS_SPACE || bpe_probe_u16_cls(s1, s2, '\n') != BPE_CLS_NEWLINE) return NULL;
    } else if (bpe_probe_u16_cls(s1, s2, 'A') != BPE_O_UPPER || bpe_probe_u16_cls(s1, s2, 'a') != BPE_O_LOWER ||
               bpe_probe_u16_cls(s1, s2, '0') != BPE_O_NUMBER || bpe_probe_u16_cls(s1, s2, ' ') != BPE_O_SPACE ||
               bpe_probe_u16_cls(s1, s2, '\n') != BPE_O_NEWLINE || bpe_probe_u16_cls(s1, s2, 0x0301u) != BPE_O_MARK) return NULL;
    bpe_model_t *m = (bpe_model_t *)calloc(1, sizeof(*m)); if (!m) return NULL;
    m->nfc_mask = has_nfc ? BPE_FLAG_NFC_UNSAFE : 0u; m->pattern = pattern; m->ignore_merges = ignore_merges ? 1 : 0; m->use_avx2 = bpe_detect_avx2();
    for (int c = 0; c < 128; c++) m->ascii_class[c] = bpe_probe_u16_cls(s1, s2, (uint32_t)c);
    memcpy(m->byte_ids, byte_ids, 256 * 4u); size_t s2b = (size_t)n_blocks * 256u;
    if (!(m->u16_stage1 = (uint8_t *)malloc(BPE_U16_STAGE1_SIZE)) || !(m->u16_stage2 = (uint8_t *)malloc(s2b))) { bpe_model_free(m); return NULL; }
    memcpy(m->u16_stage1, s1, BPE_U16_STAGE1_SIZE); memcpy(m->u16_stage2, s2, s2b); m->u16_n_blocks = n_blocks;
    int64_t max_id = 0;
    for (int i = 0; i < 256; i++) if (byte_ids[i] > max_id) max_id = byte_ids[i];
    for (int64_t r = 0; r < n_merges; r++) {
        int64_t hi = ml[r] > mr[r] ? ml[r] : mr[r];
        hi = mo[r] > hi ? mo[r] : hi;
        if (hi > max_id) max_id = hi;
    }
    if (bpe_merge_table_build(&m->merges, ml, mr, mo, n_merges, max_id, NULL) != 0 ||
        bpe_added_init(&m->added, ab, ao, ai, af, n_added, bpe_added_ascii_other_ok, m->ascii_class) != 0) { bpe_model_free(m); return NULL; }
    for (int c = 0; c < 256; c++) { uint8_t cls = c < 128 ? m->ascii_class[c] : BPE_CUT_STOP; m->ascii_cut_class[0][c] = cls; m->ascii_cut_class[1][c] = m->added.first[c] ? BPE_CUT_STOP : cls; }
    return m;
}
int32_t bpe_model_attach_nfc_check(bpe_model_t *m, const uint8_t *s1, const uint8_t *s2, uint32_t nb, const uint64_t *pairs, uint32_t np, const uint32_t *starters, uint32_t ns) {
    if (!m || !s1 || !s2 || !nb || nb > 256u || (np && !pairs) || (ns && !starters)) return BPE_ERR_ARGS;
    for (uint32_t b = 0; b < BPE_U16_STAGE1_SIZE; b++) if (s1[b] >= nb) return BPE_ERR_ARGS;
    for (uint32_t i = 1; i < np; i++) if (pairs[i - 1] >= pairs[i]) return BPE_ERR_ARGS;
    for (uint32_t i = 1; i < ns; i++) if ((starters[i - 1] >> 8) >= (starters[i] >> 8)) return BPE_ERR_ARGS;
    uint8_t *a1 = (uint8_t *)malloc(BPE_U16_STAGE1_SIZE), *a2 = (uint8_t *)malloc((size_t)nb * 256u);
    uint64_t *ap = np ? (uint64_t *)malloc((size_t)np * 8u) : NULL; uint32_t *as = ns ? (uint32_t *)malloc((size_t)ns * 4u) : NULL;
    if (!a1 || !a2 || (np && !ap) || (ns && !as)) { free(a1); free(a2); free(ap); free(as); return BPE_ERR_NOMEM; }
    memcpy(a1, s1, BPE_U16_STAGE1_SIZE); memcpy(a2, s2, (size_t)nb * 256u);
    if (np) memcpy(ap, pairs, (size_t)np * 8u);
    if (ns) memcpy(as, starters, (size_t)ns * 4u);
    free(m->nfc_stage1); free(m->nfc_stage2); free(m->nfc_pairs); free(m->nfc_starters);
    m->nfc_stage1 = a1; m->nfc_stage2 = a2; m->nfc_n_blocks = nb; m->nfc_pairs = ap; m->nfc_n_pairs = np; m->nfc_starters = as; m->nfc_n_starters = ns;
    return BPE_OK;
}
void bpe_model_free(bpe_model_t *m) {
    if (!m) return;
    free(m->u16_stage1); free(m->u16_stage2); free(m->nfc_stage1); free(m->nfc_stage2); free(m->nfc_pairs); free(m->nfc_starters);
    bpe_merge_table_free(&m->merges); free(m->vocab.slots); free(m->vocab.arena); bpe_added_free(&m->added); free(m);
}
#endif

#if BPE_UNIT_HOLDS(8)
int64_t bpe_model_build_vocab(bpe_model_t *m, const uint8_t *tokens, const int64_t *offsets, const int32_t *ids, int64_t n_tokens, int32_t n_threads) {
    return m ? bpe_vocab_build(&m->vocab, m, bpe_is_self_word, m->ignore_merges, tokens, offsets, ids, n_tokens, n_threads) : BPE_ERR_ARGS;
}
#endif

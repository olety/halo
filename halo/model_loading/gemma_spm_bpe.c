/* gemma_spm_bpe.c — exact SentencePiece-style BPE encoder for Gemma 4 (Replace(" "->"▁"), byte_fallback).
 * Parallel units (GEMMA_UNITS 1..4): 1 encode+self-check, 2 chunk dispatch, 3 model+barrier fixpoint, 4 vocab build. */
#define _POSIX_C_SOURCE 200809L
#ifndef GEMMA_UNITS
#define GEMMA_UNITS 0
#endif
#ifndef GEMMA_SPLIT_HOT
#define GEMMA_SPLIT_HOT 0
#endif
#define GEMMA_UNIT_HOLDS(u) (GEMMA_UNITS == 0 || ((GEMMA_UNITS >> (u)) & 1))
#define GEMMA_IN_SCAN (GEMMA_UNIT_HOLDS(1))
#define GEMMA_IN_UNI (GEMMA_SPLIT_HOT ? GEMMA_UNIT_HOLDS(5) : GEMMA_UNIT_HOLDS(1))
#define GEMMA_IN_MERGE (GEMMA_SPLIT_HOT ? GEMMA_UNIT_HOLDS(6) : GEMMA_UNIT_HOLDS(1))
#if GEMMA_UNITS == 0
#define GEMMA_CROSS_UNIT static
#else
#define GEMMA_CROSS_UNIT __attribute__((visibility("hidden")))
#endif
#if GEMMA_IN_SCAN
#define BPE_RT_NEED_SCAN
#endif
#if GEMMA_IN_MERGE
#define BPE_RT_NEED_MERGE
#endif
#if GEMMA_UNIT_HOLDS(2)
#define BPE_RT_NEED_DISPATCH
#endif
#if GEMMA_UNIT_HOLDS(3)
#define BPE_RT_NEED_MODEL_BUILD
#endif
#if GEMMA_UNIT_HOLDS(4)
#define BPE_RT_NEED_VOCAB_BUILD
#endif
#include "bpe_runtime.h"

enum {
    GEMMA_L2_CACHE_SLOTS = 1 << 11, GEMMA_L2_CACHE_MASK = (1 << 11) - 1, GEMMA_L2_KEY_MAX = 16, GEMMA_LINEAR_MERGE_MAX = 32,
    GEMMA_SYM_RA_SP = 1, GEMMA_SYM_RA_NL = 2, GEMMA_SYM_LA_TO_ASCII = 4, GEMMA_SYM_RA_FROM_ASCII = 8,
};
typedef struct { uint64_t key0, key1; int32_t toks[3]; uint8_t len, ntok; uint16_t pad; } gemma_l2_slot_t;
_Static_assert(sizeof(gemma_l2_slot_t) == 32, "gemma_l2_slot_t must be 32 bytes");
typedef struct { uint32_t cp; int32_t id; } gemma_char_slot_t;
typedef struct gemma_model {
    int32_t byte_fb_ids[256], ascii_init_id[128], sp_id, nl_id, use_avx2;
    gemma_char_slot_t *char_vocab; uint64_t char_mask; bpe_merge_table_t merges; uint8_t *sym_flags; int64_t ra_bits;
    uint8_t ascii_can_merge[128 * 128], ascii_starts_fast_lower[128]; bpe_vocab_t vocab; bpe_added_t added;
} gemma_model_t;
typedef struct { bpe_l1_slot_t cache[BPE_L1_CACHE_SLOTS]; gemma_l2_slot_t cache16[GEMMA_L2_CACHE_SLOTS]; bpe_merge_scratch_t scratch; int32_t *seg_syms; int64_t seg_syms_cap; } gemma_worker_t;

void gemma_model_free(gemma_model_t *m);
GEMMA_CROSS_UNIT int gemma_is_self_ascii_token(const void *, bpe_merge_scratch_t *, const uint8_t *, int64_t, int32_t);
GEMMA_CROSS_UNIT int gemma_encode_one_row(const void *, void *, bpe_row_sink_t *, const uint8_t *, int64_t, const bpe_encode_opts_t *, uint8_t *);
#if GEMMA_SPLIT_HOT
GEMMA_CROSS_UNIT int gemma_merge_piece(const gemma_model_t *, gemma_worker_t *, bpe_row_sink_t *, const uint8_t *, int64_t, const int32_t *, int32_t *, int32_t, int32_t *);
GEMMA_CROSS_UNIT int gemma_encode_segment_unicode(const gemma_model_t *, gemma_worker_t *, bpe_row_sink_t *, const uint8_t *, int64_t, uint8_t *);
#define GEMMA_DO_MERGE(m, w, s, syms, p, n, ct, cm, cn) gemma_merge_piece(m, w, s, p, n, syms, ct, cm, cn)
#define GEMMA_UNI_DECL GEMMA_CROSS_UNIT
#else
#define GEMMA_DO_MERGE(m, w, s, syms, p, n, ct, cm, cn) bpe_merge_core(&(m)->merges, &(w)->scratch, s, (m)->ascii_init_id, syms, p, n, GEMMA_LINEAR_MERGE_MAX, ct, cm, cn)
#define GEMMA_UNI_DECL static
#endif

#if GEMMA_IN_MERGE
GEMMA_CROSS_UNIT int gemma_is_self_ascii_token(const void *ctx, bpe_merge_scratch_t *sc, const uint8_t *p, int64_t n, int32_t id) {
    const gemma_model_t *m = (const gemma_model_t *)ctx;
    for (int64_t i = 0; i < n; i++) if (p[i] >= 0x80u) return 0;
    return bpe_is_self_bytes(&m->merges, sc, m->ascii_init_id, p, n, id, GEMMA_LINEAR_MERGE_MAX);
}
#if GEMMA_SPLIT_HOT
GEMMA_CROSS_UNIT int gemma_merge_piece(const gemma_model_t *m, gemma_worker_t *w, bpe_row_sink_t *sink, const uint8_t *p, int64_t n,
                                       const int32_t *syms, int32_t *ct, int32_t cmax, int32_t *cn) {
    return bpe_merge_core(&m->merges, &w->scratch, sink, m->ascii_init_id, syms, p, n, GEMMA_LINEAR_MERGE_MAX, ct, cmax, cn);
}
#endif
#endif

#if GEMMA_IN_SCAN || GEMMA_IN_UNI
static inline void gemma_l2_store(gemma_l2_slot_t *s0, uint64_t k0, uint64_t k1, int64_t len, const int32_t *toks, int32_t ntok) {
    s0->key0 = k0; s0->key1 = k1; s0->toks[0] = toks[0];
    if (ntok >= 2) s0->toks[1] = toks[1];
    if (ntok == 3) s0->toks[2] = toks[2];
    s0->len = (uint8_t)len; s0->ntok = (uint8_t)ntok;
}
static int gemma_emit_piece_long(const gemma_model_t *m, gemma_worker_t *w, bpe_row_sink_t *sink, const uint8_t *p, int64_t blen, const uint8_t *end, const int32_t *syms, int64_t n) {
    if (__builtin_expect(blen > BPE_L1_KEY_MAX && blen <= GEMMA_L2_KEY_MAX, 1)) {
        uint64_t k0 = bpe_load_key8(p, 8, end), k1 = bpe_load_key8(p + 8, blen - 8, end), h2 = bpe_hash_u128(k0, k1, (uint32_t)blen);
        gemma_l2_slot_t *s0 = &w->cache16[h2 & GEMMA_L2_CACHE_MASK];
        if (__builtin_expect(s0->len == (uint8_t)blen && s0->key0 == k0 && s0->key1 == k1, 1)) return bpe_sink_push_small(sink, s0->toks, s0->ntok);
        if (!syms) { int32_t id = bpe_vocab_find_ext(&m->vocab, k0, k1, h2, p, blen); if (id >= 0) { gemma_l2_store(s0, k0, k1, blen, &id, 1); return bpe_sink_push1(sink, id); } }
        int32_t ct[3], cn = 0;
        if (GEMMA_DO_MERGE(m, w, sink, syms, p, n, ct, 3, &cn) != 0) return -1;
        if (cn >= 1 && cn <= 3) gemma_l2_store(s0, k0, k1, blen, ct, cn);
        return 0;
    }
    if (!syms && blen <= BPE_VOCAB_MAX_KEY_LEN) { int32_t id = bpe_vocab_find_ext(&m->vocab, 0, 0, bpe_hash_bytes_long(p, blen), p, blen); if (id >= 0) return bpe_sink_push1(sink, id); }
    return GEMMA_DO_MERGE(m, w, sink, syms, p, n, NULL, 0, NULL);
}
static inline int gemma_emit_piece(const gemma_model_t *m, gemma_worker_t *w, bpe_row_sink_t *sink, const uint8_t *p, int64_t blen, const uint8_t *end, const int32_t *syms, int64_t slen) {
    if (syms && slen == 1) return bpe_sink_push1(sink, syms[0]);
    int64_t n = syms ? slen : blen;
    if (__builtin_expect(blen >= 2 && blen <= BPE_L1_KEY_MAX, 1)) {
        uint64_t key = bpe_load_key8(p, blen, end), h = bpe_hash_u64(key, (uint32_t)blen);
        bpe_l1_slot_t *l1 = &w->cache[h & BPE_L1_CACHE_MASK]; uint64_t payload = l1->payload;
        if (__builtin_expect(l1->packed_key == key && (payload & 0x0FULL) == (uint64_t)blen, 1)) return bpe_l1_emit(sink, payload);
        if (!syms) {
            int32_t id = bpe_vocab_find_le8(&m->vocab, key, h, (uint32_t)blen);
            if (id >= 0) { if (bpe_l1_can_pack(1, &id)) { l1->packed_key = key; l1->payload = bpe_l1_pack((uint32_t)blen, 1, &id); } return bpe_sink_push1(sink, id); }
        }
        int32_t ct[3], cn = 0;
        if (GEMMA_DO_MERGE(m, w, sink, syms, p, n, ct, 3, &cn) != 0) return -1;
        if (bpe_l1_can_pack(cn, ct)) { l1->packed_key = key; l1->payload = bpe_l1_pack((uint32_t)blen, cn, ct); }
        return 0;
    }
    return gemma_emit_piece_long(m, w, sink, p, blen, end, syms, n);
}
#if BPE_HAVE_X86_SIMD
#define GEMMA_SPLAT16(c) {c,c,c,c,c,c,c,c,c,c,c,c,c,c,c,c}
static inline uint32_t gemma_non_fast_lower_mask16(const uint8_t *p) {
    bpe_v16sc v; memcpy(&v, p, 16);
    const bpe_v16sc lo = GEMMA_SPLAT16(96), hi = GEMMA_SPLAT16(123), qv = GEMMA_SPLAT16('q');
    return (~(uint32_t)__builtin_ia32_pmovmskb128((bpe_v16c)((v > lo) & (hi > v) & (v != qv)))) & 0xFFFFu;
}
#endif
static inline int64_t gemma_scan_fast_lower_run(const gemma_model_t *m, const uint8_t *seg, int64_t pos, int64_t seg_len, uint8_t *prev_io) {
    int64_t j = pos + 1;
#if BPE_HAVE_X86_SIMD
    if (__builtin_expect(m->ascii_starts_fast_lower[*prev_io], 1) && __builtin_expect(j + 16 <= seg_len, 1)) {
        uint32_t nf = gemma_non_fast_lower_mask16(seg + j);
        if (__builtin_expect(nf != 0u, 1)) { uint32_t k = (uint32_t)__builtin_ctz(nf); if (k) { j += k; *prev_io = seg[j - 1]; } }
        else {
            for (j += 16; j + 16 <= seg_len; j += 16) if ((nf = gemma_non_fast_lower_mask16(seg + j))) { j += (uint32_t)__builtin_ctz(nf); break; }
            *prev_io = seg[j - 1];
        }
    }
#else
    (void)m; (void)seg; (void)seg_len; (void)prev_io;
#endif
    return j;
}
static inline int gemma_emit_ascii_checked(const gemma_model_t *m, gemma_worker_t *w, bpe_row_sink_t *s, const uint8_t *p, int64_t plen, uint8_t prev, const uint8_t *end, uint8_t *fb) {
    if (plen == 1) return bpe_sink_push1(s, m->ascii_init_id[prev]);
    if (__builtin_expect(plen > BPE_MAX_WORD_SYMS, 0)) { *fb = BPE_FB_WORD_TOO_LONG; return 1; }
    return gemma_emit_piece(m, w, s, p, plen, end, NULL, 0);
}
#endif

#if GEMMA_IN_UNI
static inline int32_t gemma_find_char_vocab(const gemma_model_t *m, uint32_t cp) {
    for (uint64_t h = bpe_mix64((uint64_t)cp) & m->char_mask;; h = (h + 1u) & m->char_mask) {
        if (m->char_vocab[h].cp == cp) return m->char_vocab[h].id;
        if (!m->char_vocab[h].cp) return -1;
    }
}
static inline uint8_t gemma_sym_flag(const gemma_model_t *m, int32_t sym) { return (uint64_t)(uint32_t)sym < (uint64_t)m->ra_bits ? m->sym_flags[sym] : 0u; }
static inline int gemma_ensure_seg_syms(gemma_worker_t *w, int64_t need) {
    if (need <= w->seg_syms_cap) return BPE_OK;
    int64_t c = w->seg_syms_cap ? w->seg_syms_cap : 256; while (c < need) c *= 2;
    int32_t *nb = (int32_t *)realloc(w->seg_syms, (size_t)c * 4u); if (!nb) return BPE_ERR_NOMEM;
    w->seg_syms = nb; w->seg_syms_cap = c; return BPE_OK;
}
static int gemma_flush_checked(const gemma_model_t *m, gemma_worker_t *w, bpe_row_sink_t *s, const uint8_t *p, int64_t blen, const uint8_t *end, int64_t slen, uint8_t *fb) {
    if (__builtin_expect(slen > BPE_MAX_WORD_SYMS, 0)) { *fb = BPE_FB_WORD_TOO_LONG; return 1; }
    return gemma_emit_piece(m, w, s, p, blen, end, w->seg_syms, slen);
}
static inline int gemma_decode_nonascii(const gemma_model_t *m, const uint8_t *seg, int64_t pos, int64_t len, int64_t *st, int32_t cur[4], int32_t *nc) {
    uint32_t cp = 0; if (__builtin_expect(bpe_decode_utf8(seg, pos, len, st, &cp) != 0, 0)) return -1;
    int32_t cid = gemma_find_char_vocab(m, cp);
    if (cid >= 0) { cur[0] = cid; *nc = 1; }
    else { for (int64_t b = 0; b < *st; b++) cur[b] = m->byte_fb_ids[seg[pos + b]]; *nc = (int32_t)*st; }
    return 0;
}
GEMMA_UNI_DECL int gemma_encode_segment_unicode(const gemma_model_t *m, gemma_worker_t *w, bpe_row_sink_t *s, const uint8_t *seg, int64_t len, uint8_t *fb) {
    const uint8_t *end = seg + len, *cm = m->ascii_can_merge;
    int64_t sym_len = 0, pstart = 0; int32_t prev_sym = -1; int prev_ascii = 0; uint8_t prev_ab = 0;
    for (int64_t pos = 0; pos < len;) {
        if (!sym_len && seg[pos] < 0x80u) {
            while (pos < len && seg[pos] < 0x80u) {
                uint8_t prev = seg[pos]; int64_t j = gemma_scan_fast_lower_run(m, seg, pos, len, &prev);
                while (j < len && seg[j] < 0x80u && cm[((uint32_t)prev << 7) | seg[j]]) prev = seg[j++];
                int64_t plen = j - pos;
                if (__builtin_expect(j == len || seg[j] < 0x80u, 1)) {
                    int rc = gemma_emit_ascii_checked(m, w, s, seg + pos, plen, prev, end, fb); if (__builtin_expect(rc != 0, 0)) return rc;
                    pos = j; continue;
                }
                int64_t step = 0; int32_t cur[4], nc = 0;
                if (__builtin_expect(gemma_decode_nonascii(m, seg, j, len, &step, cur, &nc) != 0, 0)) { *fb = BPE_FB_INVALID_UTF8; return 1; }
                int cut = !(gemma_sym_flag(m, cur[0]) & GEMMA_SYM_RA_FROM_ASCII) || (cur[0] == m->sp_id && !(gemma_sym_flag(m, m->ascii_init_id[prev]) & GEMMA_SYM_RA_SP));
                if (cut) {
                    int rc = gemma_emit_ascii_checked(m, w, s, seg + pos, plen, prev, end, fb); if (__builtin_expect(rc != 0, 0)) return rc;
                    if (gemma_ensure_seg_syms(w, nc) != BPE_OK) { s->err = BPE_ERR_NOMEM; return -1; }
                    memcpy(w->seg_syms, cur, (size_t)nc * 4u); sym_len = nc; pstart = j;
                } else {
                    if (__builtin_expect(plen + nc > BPE_MAX_WORD_SYMS, 0)) { *fb = BPE_FB_WORD_TOO_LONG; return 1; }
                    if (gemma_ensure_seg_syms(w, plen + nc) != BPE_OK) { s->err = BPE_ERR_NOMEM; return -1; }
                    for (int64_t k = 0; k < plen; k++) w->seg_syms[k] = m->ascii_init_id[seg[pos + k]];
                    memcpy(w->seg_syms + plen, cur, (size_t)nc * 4u); sym_len = plen + nc; pstart = pos;
                }
                prev_sym = cur[nc - 1]; prev_ascii = 0; pos = j + step; break;
            }
            continue;
        }
        uint8_t b0 = seg[pos];
        if (b0 < 0x80u) {
            int32_t s0 = m->ascii_init_id[b0]; uint8_t pf = gemma_sym_flag(m, prev_sym);
            int cut = !(pf & GEMMA_SYM_LA_TO_ASCII) || (s0 == m->sp_id && !(pf & GEMMA_SYM_RA_SP)) || (m->nl_id >= 0 && s0 == m->nl_id && !(pf & GEMMA_SYM_RA_NL)) || (prev_ascii && !cm[((uint32_t)prev_ab << 7) | b0]);
            if (cut) { int rc = gemma_flush_checked(m, w, s, seg + pstart, pos - pstart, end, sym_len, fb); if (__builtin_expect(rc != 0, 0)) return rc; sym_len = 0; continue; }
            if (gemma_ensure_seg_syms(w, sym_len + 1) != BPE_OK) { s->err = BPE_ERR_NOMEM; return -1; }
            w->seg_syms[sym_len++] = s0; prev_sym = s0; prev_ascii = 1; prev_ab = b0; pos++; continue;
        }
        int64_t step = 0; int32_t cur[4], nc = 0;
        if (__builtin_expect(gemma_decode_nonascii(m, seg, pos, len, &step, cur, &nc) != 0, 0)) { *fb = BPE_FB_INVALID_UTF8; return 1; }
        if (sym_len > 0) {
            int32_t s0 = cur[0]; uint8_t pf = gemma_sym_flag(m, prev_sym);
            if ((s0 == m->sp_id && !(pf & GEMMA_SYM_RA_SP)) || (m->nl_id >= 0 && s0 == m->nl_id && !(pf & GEMMA_SYM_RA_NL)) || (prev_ascii && !(gemma_sym_flag(m, s0) & GEMMA_SYM_RA_FROM_ASCII))) {
                int rc = gemma_flush_checked(m, w, s, seg + pstart, pos - pstart, end, sym_len, fb); if (__builtin_expect(rc != 0, 0)) return rc; sym_len = 0;
            }
        }
        if (!sym_len) pstart = pos;
        if (gemma_ensure_seg_syms(w, sym_len + nc) != BPE_OK) { s->err = BPE_ERR_NOMEM; return -1; }
        for (int32_t k = 0; k < nc; k++) w->seg_syms[sym_len++] = cur[k];
        prev_sym = cur[nc - 1]; prev_ascii = 0; pos += step;
    }
    return sym_len > 0 ? gemma_flush_checked(m, w, s, seg + pstart, len - pstart, end, sym_len, fb) : 0;
}
#endif

#if GEMMA_IN_SCAN
static int gemma_encode_segment_ascii(const gemma_model_t *m, gemma_worker_t *w, bpe_row_sink_t *s, const uint8_t *seg, int64_t len, uint8_t *fb) {
    const uint8_t *end = seg + len, *cm = m->ascii_can_merge;
    for (int64_t i = 0, j; i < len; i = j) {
        uint8_t prev = seg[i]; j = gemma_scan_fast_lower_run(m, seg, i, len, &prev);
        while (j < len && cm[((uint32_t)prev << 7) | seg[j]]) prev = seg[j++];
        int rc = gemma_emit_ascii_checked(m, w, s, seg + i, j - i, prev, end, fb); if (__builtin_expect(rc != 0, 0)) return rc;
    }
    return 0;
}
static inline int gemma_encode_seg(const gemma_model_t *m, gemma_worker_t *w, bpe_row_sink_t *s, const uint8_t *seg, int64_t len, int ascii, uint8_t *fb) {
    return len <= 0 ? 0 : (ascii ? gemma_encode_segment_ascii(m, w, s, seg, len, fb) : gemma_encode_segment_unicode(m, w, s, seg, len, fb));
}
GEMMA_CROSS_UNIT int gemma_encode_one_row(const void *mv, void *wv, bpe_row_sink_t *s, const uint8_t *p, int64_t len, const bpe_encode_opts_t *opts, uint8_t *fb) {
    const gemma_model_t *m = (const gemma_model_t *)mv; gemma_worker_t *w = (gemma_worker_t *)wv;
    uint32_t scan = bpe_scan_dispatch(m->use_avx2, &m->added, p, len); int ascii = (scan & BPE_SCAN_NON_ASCII) == 0;
    if (!(m->added.mode == BPE_ADDED_MODE_INLINE && (scan & BPE_SCAN_HAS_TRIGGER))) return gemma_encode_seg(m, w, s, p, len, ascii, fb);
    int64_t seg_start = 0;
    for (int64_t i = 0; i < len;) {
        int32_t aid = 0; int64_t ml = m->added.first[p[i]] ? bpe_added_match_trie(&m->added, p + i, len - i, &aid) : 0;
        if (ml > 0) {
            if (__builtin_expect(opts->encode_special_tokens != 0, 0)) { *fb = BPE_FB_ADDED_TOKEN; return 1; }
            int rc = gemma_encode_seg(m, w, s, p + seg_start, i - seg_start, ascii, fb); if (rc != 0) return rc;
            if (bpe_sink_push1(s, aid) != 0) return -1;
            i += ml; seg_start = i; continue;
        }
        i++;
    }
    return gemma_encode_seg(m, w, s, p + seg_start, len - seg_start, ascii, fb);
}
#endif

#if GEMMA_UNIT_HOLDS(2)
static void *gemma_worker_new(void *unused) {
    (void)unused; void *ptr = NULL;
    if (posix_memalign(&ptr, 64, sizeof(gemma_worker_t)) != 0 || !ptr) return NULL;
    memset(ptr, 0, sizeof(gemma_worker_t)); return ptr;
}
static void gemma_worker_del(void *wv) { gemma_worker_t *w = (gemma_worker_t *)wv; free(w->scratch.symbols); free(w->scratch.queue); free(w->seg_syms); free(w); }
int32_t gemma_encode_chunks(const gemma_model_t *m, int32_t nt, const bpe_str_t *rows, const bpe_encode_opts_t *opts, bpe_chunk_out_t *chunks, int32_t nc) {
    return m ? bpe_run_chunks(m, &m->added, NULL, gemma_encode_one_row, gemma_worker_new, gemma_worker_del, nt, rows, opts, chunks, nc) : BPE_ERR_ARGS;
}
#endif

#if GEMMA_UNIT_HOLDS(3)
static int gemma_added_utf8_ok(const uint8_t *p, int32_t n, const void *unused) {
    (void)unused;
    for (int64_t pos = 0, st = 0; pos < n; pos += st) { uint32_t cp = 0; if (bpe_decode_utf8(p, pos, n, &st, &cp) != 0) return 0; }
    return 1;
}
static int gemma_compute_barrier_tables(gemma_model_t *m, int64_t vc, const int32_t *ml_in, const int32_t *mr_in, const int32_t *mo_in, int64_t nm, int has_dup) {
    uint8_t *sf = (uint8_t *)calloc(vc > 0 ? (size_t)vc : 1u, 1); if (!sf) return -1;
    memset(m->ascii_can_merge, 0, sizeof(m->ascii_can_merge)); memset(m->ascii_starts_fast_lower, 0, sizeof(m->ascii_starts_fast_lower));
    if (!nm) { m->sym_flags = sf; m->ra_bits = vc; return 0; }
    int32_t *dl = NULL, *dr = NULL, *dw = NULL; const int32_t *ml = ml_in, *mr = mr_in, *mo = mo_in; int64_t nl = nm;
    if (has_dup) {
        uint64_t mcap = m->merges.mask + 1u; nl = 0;
        for (uint64_t h = 0; h < mcap; h++) if (m->merges.cmerges[h] != UINT64_MAX) nl++;
        dl = (int32_t *)malloc((size_t)(nl ? nl : 1) * 4u); dr = (int32_t *)malloc((size_t)(nl ? nl : 1) * 4u); dw = (int32_t *)malloc((size_t)(nl ? nl : 1) * 4u);
        if (!dl || !dr || !dw) { free(sf); free(dl); free(dr); free(dw); return -1; }
        for (uint64_t h = 0, idx = 0; h < mcap; h++) {
            uint64_t v = m->merges.cmerges[h]; if (v == UINT64_MAX) continue;
            dl[idx] = (int32_t)(v >> 44); dr[idx] = (int32_t)((v >> 24) & 0xFFFFFu); dw[idx++] = m->merges.merge_out[v & 0xFFFFFFu];
        }
        ml = dl; mr = dr; mo = dw;
    }
    uint64_t *llo = (uint64_t *)calloc((size_t)vc, 8u), *lhi = (uint64_t *)calloc((size_t)vc, 8u), *rlo = (uint64_t *)calloc((size_t)vc, 8u), *rhi = (uint64_t *)calloc((size_t)vc, 8u);
    if (!llo || !lhi || !rlo || !rhi) { free(sf); free(dl); free(dr); free(dw); free(llo); free(lhi); free(rlo); free(rhi); return -1; }
    for (int c = 0; c < 128; c++) { int32_t s = m->ascii_init_id[c]; if (c < 64) { llo[s] |= 1ULL << c; rlo[s] |= 1ULL << c; } else { lhi[s] |= 1ULL << (c - 64); rhi[s] |= 1ULL << (c - 64); } }
    for (int ch = 1; ch;) {
        ch = 0;
        for (int64_t i = 0; i < nl; i++) {
            uint32_t l = (uint32_t)ml[i], r = (uint32_t)mr[i], w = (uint32_t)mo[i];
            if ((llo[w] | llo[l]) != llo[w] || (lhi[w] | lhi[l]) != lhi[w]) { llo[w] |= llo[l]; lhi[w] |= lhi[l]; ch = 1; }
            if ((rlo[w] | rlo[r]) != rlo[w] || (rhi[w] | rhi[r]) != rhi[w]) { rlo[w] |= rlo[r]; rhi[w] |= rhi[r]; ch = 1; }
        }
    }
    uint64_t can_lo[128] = {0}, can_hi[128] = {0}, sp_bit = 1ULL << (uint32_t)' ', nl_bit = m->nl_id >= 0 ? (1ULL << (uint32_t)'\n') : 0ULL;
    for (int64_t i = 0; i < nl; i++) {
        uint32_t l = (uint32_t)ml[i], r = (uint32_t)mr[i]; uint64_t rl = rlo[l], rh = rhi[l], ll = llo[r], lh = lhi[r];
        if (ll | lh) sf[l] |= GEMMA_SYM_LA_TO_ASCII;
        if (rl | rh) sf[r] |= GEMMA_SYM_RA_FROM_ASCII;
        if (ll & sp_bit) sf[l] |= GEMMA_SYM_RA_SP;
        if (nl_bit && (ll & nl_bit)) sf[l] |= GEMMA_SYM_RA_NL;
        while (rl) { int a = __builtin_ctzll(rl); rl &= rl - 1u; can_lo[a] |= ll; can_hi[a] |= lh; }
        while (rh) { int a = 64 + __builtin_ctzll(rh); rh &= rh - 1u; can_lo[a] |= ll; can_hi[a] |= lh; }
    }
    for (int ch = 1; ch;) {
        ch = 0;
        for (int64_t i = nl - 1; i >= 0; i--) {
            uint8_t fw = sf[mo[i]]; if (!fw) continue;
            uint8_t rp = fw & (GEMMA_SYM_RA_SP | GEMMA_SYM_RA_NL | GEMMA_SYM_LA_TO_ASCII), lp = fw & GEMMA_SYM_RA_FROM_ASCII;
            if ((sf[mr[i]] | rp) != sf[mr[i]]) { sf[mr[i]] |= rp; ch = 1; }
            if ((sf[ml[i]] | lp) != sf[ml[i]]) { sf[ml[i]] |= lp; ch = 1; }
        }
    }
    for (int a = 0; a < 128; a++) for (int b = 0; b < 128; b++) m->ascii_can_merge[(a << 7) | b] = (uint8_t)(b < 64 ? ((can_lo[a] >> b) & 1u) : ((can_hi[a] >> (b - 64)) & 1u));
    int clique = 1;
    for (int a = 'a'; a <= 'z' && clique; a++) if (a != 'q') for (int b = 'a'; b <= 'z'; b++) if (b != 'q' && !m->ascii_can_merge[(a << 7) | b]) { clique = 0; break; }
    if (clique) for (int a = 0; a < 128; a++) { int ok = 1; for (int b = 'a'; b <= 'z'; b++) if (b != 'q' && !m->ascii_can_merge[(a << 7) | b]) { ok = 0; break; } m->ascii_starts_fast_lower[a] = (uint8_t)ok; }
    free(dl); free(dr); free(dw); free(llo); free(lhi); free(rlo); free(rhi); m->sym_flags = sf; m->ra_bits = vc; return 0;
}
gemma_model_t *gemma_model_create(const int32_t *bf, const int32_t *ac, int32_t sp_id, int32_t nl_id, const uint32_t *cc, const int32_t *ci, int64_t nc,
                                  const int32_t *ml, const int32_t *mr, const int32_t *mo, int64_t nm, const uint8_t *ab, const int32_t *ao, const int32_t *ai, const uint8_t *af, int32_t na) {
    if (!bf || !ac || sp_id < 0 || nc < 0 || nm < 0 || na < 0 || (nc > 0 && (!cc || !ci)) || (nm > 0 && (!ml || !mr || !mo)) || (na > 0 && (!ao || !ai))) return NULL;
    int64_t max_id = sp_id;
    for (int b = 0; b < 256; b++) { if (bf[b] < 0) return NULL; if (bf[b] > max_id) max_id = bf[b]; }
    gemma_model_t *m = (gemma_model_t *)calloc(1, sizeof(*m)); if (!m) return NULL;
    memcpy(m->byte_fb_ids, bf, 256 * 4u); m->sp_id = sp_id; m->use_avx2 = bpe_detect_avx2();
    for (int c = 0; c < 128; c++) { m->ascii_init_id[c] = c == ' ' ? sp_id : (ac[c] >= 0 ? ac[c] : bf[c]); if (m->ascii_init_id[c] > max_id) max_id = m->ascii_init_id[c]; }
    m->nl_id = (nl_id >= 0 && nl_id != sp_id && nl_id == m->ascii_init_id['\n']) ? nl_id : -1;
    if (m->nl_id > max_id) max_id = m->nl_id;
    uint64_t ccap = bpe_pow2_for_load75((uint64_t)nc + 1u);
    if (!ccap || !(m->char_vocab = (gemma_char_slot_t *)calloc(ccap, sizeof(*m->char_vocab)))) { gemma_model_free(m); return NULL; }
    m->char_mask = ccap - 1u; int saw_sp = 0;
    for (int64_t i = 0; i < nc; i++) {
        uint32_t cp = cc[i]; int32_t id = ci[i];
        if (cp < 0x80u || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu) || id < 0) continue;
        if (cp == 0x2581u) { saw_sp = 1; id = sp_id; }
        if (id > max_id) max_id = id;
        uint64_t h = bpe_mix64((uint64_t)cp) & m->char_mask;
        while (m->char_vocab[h].cp != 0u && m->char_vocab[h].cp != cp) h = (h + 1u) & m->char_mask;
        m->char_vocab[h] = (gemma_char_slot_t){cp, id};
    }
    if (!saw_sp) { uint64_t h = bpe_mix64(0x2581ULL) & m->char_mask; while (m->char_vocab[h].cp != 0u && m->char_vocab[h].cp != 0x2581u) h = (h + 1u) & m->char_mask; m->char_vocab[h] = (gemma_char_slot_t){0x2581u, sp_id}; }
    for (int64_t r = 0; r < nm; r++) {
        if (ml[r] < 0 || mr[r] < 0 || mo[r] < 0) { gemma_model_free(m); return NULL; }
        int64_t hi = ml[r] > mr[r] ? ml[r] : mr[r]; hi = mo[r] > hi ? mo[r] : hi;
        if (hi > max_id) max_id = hi;
    }
    int has_dup = 0;
    if (bpe_merge_table_build(&m->merges, ml, mr, mo, nm, max_id, &has_dup) != 0 ||
        gemma_compute_barrier_tables(m, max_id + 1, ml, mr, mo, nm, has_dup) != 0 ||
        bpe_added_init(&m->added, ab, ao, ai, af, na, gemma_added_utf8_ok, NULL) != 0) { gemma_model_free(m); return NULL; }
    return m;
}
void gemma_model_free(gemma_model_t *m) {
    if (!m) return;
    free(m->char_vocab); bpe_merge_table_free(&m->merges); free(m->sym_flags); free(m->vocab.slots); free(m->vocab.arena); bpe_added_free(&m->added); free(m);
}
#endif

#if GEMMA_UNIT_HOLDS(4)
int64_t gemma_model_build_ascii_vocab(gemma_model_t *m, const uint8_t *toks, const int64_t *offs, const int32_t *ids, int64_t nt, int32_t threads) {
    return m ? bpe_vocab_build(&m->vocab, m, gemma_is_self_ascii_token, 0, toks, offs, ids, nt, threads) : BPE_ERR_ARGS;
}
#endif

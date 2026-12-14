/* Parallel BYTE_ARRAY Parquet column decoder into Arrow buffers (data pages v1/v2, PLAIN/dict, UNCOMPRESSED/SNAPPY,
 * max_def <= 1). PLAIN pages stream through a 256 KiB per-thread Snappy window directly into the Arrow data buffer. */
#ifndef PQ_UNITS
#define PQ_UNITS 0
#endif
#define PQ_UNIT_HOLDS(u) (PQ_UNITS == 0 || ((PQ_UNITS >> (u)) & 1))
#if PQ_UNITS == 0
#define PQ_CROSS_UNIT static
#else
#define PQ_CROSS_UNIT __attribute__((visibility("hidden")))
#endif
#if defined(__GNUC__) && !defined(PQ_USE_STD_HEADERS) && !PQ_UNIT_HOLDS(1)
typedef __SIZE_TYPE__ size_t;
typedef __INT8_TYPE__ int8_t;
typedef __UINT8_TYPE__ uint8_t;
typedef __INT16_TYPE__ int16_t;
typedef __UINT16_TYPE__ uint16_t;
typedef __INT32_TYPE__ int32_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __INT64_TYPE__ int64_t;
typedef __UINT64_TYPE__ uint64_t;
#ifndef NULL
#define NULL ((void *)0)
#endif
void *malloc(size_t) __attribute__((__nothrow__, __leaf__, __malloc__));
void *calloc(size_t, size_t) __attribute__((__nothrow__, __leaf__, __malloc__));
void *realloc(void *, size_t) __attribute__((__nothrow__, __leaf__));
void free(void *) __attribute__((__nothrow__, __leaf__));
#else
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#if PQ_UNIT_HOLDS(1)
#include <pthread.h>
#endif
#endif

#define PQ_MEMCPY  __builtin_memcpy
#define PQ_MEMMOVE __builtin_memmove
#define PQ_MEMSET  __builtin_memset

enum {
    PAGE_DATA = 0, PAGE_DICTIONARY = 2, PAGE_DATA_V2 = 3,
    ENC_PLAIN = 0, ENC_PLAIN_DICTIONARY = 2, ENC_RLE = 3, ENC_RLE_DICTIONARY = 8,
    CODEC_UNCOMPRESSED = 0, CODEC_SNAPPY = 1, E_SHAPE = -1, E_PARSE = -2, E_MEMORY = -3, E_WINDOW = -4,
    PQ_WIN_HIST = 65536, PQ_WIN_FLUSH = 65536 + 196608, PQ_WIN_CAP = 65536 + 196608 + 128, PQ_FAST_OUT_SLOP = 72, PQ_FAST_IN_SLOP = 20,
};
typedef struct {
    int32_t type, encoding, def_encoding, v2_compressed, direct_plain;
    int64_t num_values, num_nulls, payload, compressed, uncompressed, def_bytes, rep_bytes, levels_bytes, slot, first_row, first_value, value_bytes, first_byte;
} page;
typedef struct {
    const uint8_t *chunk; int64_t chunk_len, codec, max_def, n_pages, n_rows, n_values, n_bytes, dict_page, dict_n, next;
    page *pages; uint8_t *scratch, *present, *data, *wins; const uint8_t **value_at, **dict_at; uint32_t *value_len, *dict_len;
    int32_t *offsets32; int64_t *offsets64; int32_t error, direct_mode, next_tid;
} column;
typedef struct { const uint8_t *p, *end; int bad; } reader;
typedef struct { int64_t skip, row, row_end, n_vals, vals_done, byte, byte_end, rem; int32_t has_nulls, in_str, len_have; uint8_t len_buf[4]; } plain_emitter;

static inline uint32_t read_u32_le(const uint8_t *p) { uint32_t v; PQ_MEMCPY(&v, p, 4); return v; }
static inline uint64_t read_varint(reader *r) {
    uint64_t v = 0;
    for (int sh = 0; sh < 64; sh += 7) {
        if (r->p >= r->end) { r->bad = 1; return 0; }
        uint8_t b = *r->p++; v |= (uint64_t)(b & 0x7f) << sh; if (!(b & 0x80)) return v;
    }
    r->bad = 1; return 0;
}
PQ_CROSS_UNIT int pq_snappy_decompress(const uint8_t *, int64_t, uint8_t *, int64_t, int64_t);
PQ_CROSS_UNIT int pq_fill_direct_plain(column *, page *, uint8_t *);
PQ_CROSS_UNIT void pq_plain_emitter_init(plain_emitter *, page *, int64_t);
PQ_CROSS_UNIT int pq_plain_emit_chunk(plain_emitter *, column *, const uint8_t *, int64_t);
PQ_CROSS_UNIT int pq_plain_emit_finish(plain_emitter *, column *);
PQ_CROSS_UNIT int pq_scan_one_page(column *, page *);
PQ_CROSS_UNIT int pq_run_scan_workers(column *, int);

#if PQ_UNIT_HOLDS(3) || PQ_UNIT_HOLDS(4)
static inline int snappy_next_op(const uint8_t **pp, const uint8_t *end, int64_t *len_out, int64_t *off_out) {
    const uint8_t *p = *pp; uint8_t tag = *p++; int64_t len, off = 0;
    switch (tag & 3) {
    case 0:
        len = tag >> 2;
        if (len >= 60) {
            int ex = (int)len - 59; if (end - p < ex) return E_PARSE;
            len = 0; for (int i = 0; i < ex; i++) len |= (int64_t)p[i] << (8 * i); p += ex;
        }
        *pp = p; *len_out = len + 1; return 0;
    case 1: if (p >= end) return E_PARSE; len = ((tag >> 2) & 7) + 4; off = ((int64_t)(tag >> 5) << 8) | *p++; break;
    case 2: if (end - p < 2) return E_PARSE; len = (tag >> 2) + 1; off = (int64_t)p[0] | ((int64_t)p[1] << 8); p += 2; break;
    default: if (end - p < 4) return E_PARSE; len = (tag >> 2) + 1; off = (int64_t)read_u32_le(p); p += 4;
    }
    *pp = p; *len_out = len; *off_out = off; return 1;
}
#define PQ_E1(t) (uint16_t)(((((t) >> 2) & 7) + 4) | (1u << 8) | (((uint16_t)((t) >> 5)) << 12))
#define PQ_E2(t) (uint16_t)((((t) >> 2) + 1) | (2u << 8))
#define PQ_E3(t) (uint16_t)((((t) >> 2) + 1) | (4u << 8))
#define PQ_R4(b) 0, PQ_E1((b) + 1), PQ_E2((b) + 2), PQ_E3((b) + 3)
#define PQ_R16(b) PQ_R4(b), PQ_R4((b) + 4), PQ_R4((b) + 8), PQ_R4((b) + 12)
#define PQ_R64(b) PQ_R16(b), PQ_R16((b) + 16), PQ_R16((b) + 32), PQ_R16((b) + 48)
static const uint16_t snappy_lut[256] = {PQ_R64(0), PQ_R64(64), PQ_R64(128), PQ_R64(192)};
static const uint32_t snappy_copy_mask[4] = {0u, 0xffu, 0xffffu, 0xffffffffu};
static inline void snappy_copy_slow(uint8_t *dst, const uint8_t *src, int64_t off, int64_t len) {
    if (off >= 16) for (int64_t i = 0; i < len; i += 16) PQ_MEMCPY(dst + i, src + i, 16);
    else if (off >= 8) for (int64_t i = 0; i < len; i += 8) PQ_MEMCPY(dst + i, src + i, 8);
    else if (off == 1) { uint64_t pat = (uint64_t)src[0] * 0x0101010101010101ULL; for (int64_t i = 0; i < len; i += 8) PQ_MEMCPY(dst + i, &pat, 8); }
    else { int64_t st = off; while (st < 8) st += off; for (int64_t i = 0; i < st; i++) dst[i] = src[i]; for (int64_t i = st; i < len; i += 8) PQ_MEMCPY(dst + i, dst + i - st, 8); }
}
static inline __attribute__((always_inline)) int snappy_fast_burst(const uint8_t **pp, const uint8_t *in_fast, const uint8_t *end, uint8_t *buf, int64_t *pos_p, int64_t pos_limit, int64_t *rem_p, int64_t expected_out, int windowed) {
    const uint8_t *p = *pp; int64_t pos = *pos_p, out_rem = *rem_p;
    while (p < in_fast && pos < pos_limit && out_rem > PQ_FAST_OUT_SLOP) {
        uint8_t tag = *p++;
        if ((tag & 3) == 0) {
            int64_t len = (tag >> 2) + 1;
            if (__builtin_expect(len <= 16, 1)) PQ_MEMCPY(buf + pos, p, 16);
            else if (len <= 60) {
                if (end - p < len) return E_PARSE;
                if (end - p >= 64) for (int64_t i = 0; i < len; i += 16) PQ_MEMCPY(buf + pos + i, p + i, 16);
                else PQ_MEMCPY(buf + pos, p, (size_t)len);
            } else { p--; break; }
            p += len; pos += len; out_rem -= len; continue;
        }
        uint16_t e = snappy_lut[tag];
        int64_t len = e & 0x7f, off = ((int64_t)(e & 0x7000) >> 4) | (int64_t)(read_u32_le(p) & snappy_copy_mask[tag & 3]);
        p += (e >> 8) & 7;
        if (__builtin_expect((uint64_t)(off - 1) >= (uint64_t)pos, 0)) return (!windowed || off <= 0 || off > expected_out - out_rem) ? E_PARSE : E_WINDOW;
        uint8_t *dst = buf + pos;
        if (__builtin_expect(off >= 16 && len <= 16, 1)) PQ_MEMCPY(dst, dst - off, 16); else snappy_copy_slow(dst, dst - off, off, len);
        pos += len; out_rem -= len;
    }
    *pp = p; *pos_p = pos; *rem_p = out_rem; return 0;
}
#endif

#if PQ_UNIT_HOLDS(4)
PQ_CROSS_UNIT int pq_snappy_decompress(const uint8_t *in, int64_t in_len, uint8_t *out, int64_t out_len, int64_t need) {
    reader r = {in, in + in_len, 0};
    if ((int64_t)read_varint(&r) != out_len || r.bad || need > out_len) return E_PARSE;
    const uint8_t *p = r.p, *end = in + in_len, *in_fast = (end - p > PQ_FAST_IN_SLOP) ? (end - PQ_FAST_IN_SLOP) : p;
    int64_t o = 0, out_rem = out_len, out_fast = out_len - PQ_FAST_OUT_SLOP; int full = need == out_len;
    while (p < end && (full || o < need)) {
        if (full) { int rc = snappy_fast_burst(&p, in_fast, end, out, &o, out_fast, &out_rem, out_len, 0); if (rc) return rc; if (p >= end) break; }
        int64_t len, off = 0; int kind = snappy_next_op(&p, end, &len, &off); if (kind < 0) return kind;
        int64_t copy = full ? len : (need - o < len ? need - o : len);
        if (kind == 0) { if (end - p < len || out_rem < len) return E_PARSE; PQ_MEMCPY(out + o, p, (size_t)copy); p += len; }
        else {
            if (off <= 0 || off > o || out_rem < len) return E_PARSE;
            uint8_t *dst = out + o;
            if (off >= copy) PQ_MEMCPY(dst, dst - off, (size_t)copy); else for (int64_t i = 0; i < copy; i++) dst[i] = dst[i - off];
        }
        o += copy; out_rem -= len;
    }
    return full ? (o == out_len ? 0 : E_PARSE) : (o >= need ? 0 : E_PARSE);
}
#endif

#if PQ_UNIT_HOLDS(5)
static inline void emit_offset(column *c, int64_t row, int64_t byte) { if (c->offsets64) c->offsets64[row + 1] = byte; else c->offsets32[row + 1] = (int32_t)byte; }
PQ_CROSS_UNIT int pq_plain_emit_chunk(plain_emitter *st, column *c, const uint8_t *src, int64_t avail) {
    if (st->skip > 0) { int64_t tk = avail < st->skip ? avail : st->skip; src += tk; avail -= tk; st->skip -= tk; }
    uint8_t *data = c->data; const uint8_t *present = c->present;
    while (avail > 0) {
        if (st->in_str) {
            int64_t tk = avail < st->rem ? avail : st->rem; if (st->byte + tk > st->byte_end) return E_PARSE;
            PQ_MEMCPY(data + st->byte, src, (size_t)tk); src += tk; avail -= tk; st->byte += tk; st->rem -= tk;
            if (!st->rem) { emit_offset(c, st->row++, st->byte); st->vals_done++; st->in_str = 0; }
            continue;
        }
        if (st->vals_done >= st->n_vals) return E_PARSE;
        uint32_t slen;
        if (!st->len_have && avail >= 4) { slen = read_u32_le(src); src += 4; avail -= 4; }
        else {
            while (st->len_have < 4 && avail > 0) { st->len_buf[st->len_have++] = *src++; avail--; }
            if (st->len_have < 4) break;
            slen = read_u32_le(st->len_buf); st->len_have = 0;
        }
        if (st->has_nulls) while (st->row < st->row_end && !present[st->row]) emit_offset(c, st->row++, st->byte);
        if (st->row >= st->row_end) return E_PARSE;
        if ((int64_t)slen <= avail) {
            if (st->byte + (int64_t)slen > st->byte_end) return E_PARSE;
            if (slen) PQ_MEMCPY(data + st->byte, src, slen);
            src += slen; avail -= (int64_t)slen; st->byte += (int64_t)slen; emit_offset(c, st->row++, st->byte); st->vals_done++;
        } else { st->in_str = 1; st->rem = (int64_t)slen; }
    }
    return 0;
}
PQ_CROSS_UNIT int pq_plain_emit_finish(plain_emitter *st, column *c) {
    if (st->skip || st->in_str || st->len_have || st->vals_done != st->n_vals || st->byte != st->byte_end) return E_PARSE;
    while (st->row < st->row_end) { if (c->present[st->row]) return E_PARSE; emit_offset(c, st->row++, st->byte); }
    return 0;
}
PQ_CROSS_UNIT void pq_plain_emitter_init(plain_emitter *st, page *pg, int64_t skip) {
    *st = (plain_emitter){.skip = skip, .row = pg->first_row, .row_end = pg->first_row + pg->num_values, .n_vals = pg->num_values - pg->num_nulls, .byte = pg->first_byte, .byte_end = pg->first_byte + pg->value_bytes, .has_nulls = pg->num_nulls > 0};
}
#endif

#if PQ_UNIT_HOLDS(3)
static int flush_window(plain_emitter *st, column *c, uint8_t *win, int64_t *wp, int64_t *fp) {
    int64_t w = *wp, fl = *fp; if (w > fl) { int rc = pq_plain_emit_chunk(st, c, win + fl, w - fl); if (rc) return rc; }
    int64_t keep = w < PQ_WIN_HIST ? w : PQ_WIN_HIST; if (keep && w > keep) PQ_MEMMOVE(win, win + w - keep, (size_t)keep);
    *wp = *fp = keep; return 0;
}
static int stream_snappy_plain(column *c, page *pg, const uint8_t *in, int64_t in_len, int64_t expected, int64_t skip, uint8_t *win) {
    reader r = {in, in + in_len, 0}; if ((int64_t)read_varint(&r) != expected || r.bad) return E_PARSE;
    const uint8_t *p = r.p, *end = in + in_len, *in_fast = (end - p > PQ_FAST_IN_SLOP) ? (end - PQ_FAST_IN_SLOP) : p;
    plain_emitter st; pq_plain_emitter_init(&st, pg, skip);
    int64_t w = 0, fl = 0, rem = expected, w_fast = PQ_WIN_FLUSH - PQ_FAST_OUT_SLOP;
    while (p < end) {
        int rc = snappy_fast_burst(&p, in_fast, end, win, &w, w_fast, &rem, expected, 1); if (rc) return rc;
        if (w >= w_fast) { if ((rc = flush_window(&st, c, win, &w, &fl))) return rc; if (p < in_fast && rem > PQ_FAST_OUT_SLOP && ((*p & 3) || (*p >> 2) < 60)) continue; }
        if (p >= end) break;
        int64_t len, off = 0; int kind = snappy_next_op(&p, end, &len, &off); if (kind < 0) return kind;
        if (kind == 0) {
            if (end - p < len || rem < len) return E_PARSE;
            while (len > 0) {
                if (w >= PQ_WIN_FLUSH && (rc = flush_window(&st, c, win, &w, &fl))) return rc;
                int64_t room = PQ_WIN_FLUSH - w, step = len < room ? len : room;
                PQ_MEMCPY(win + w, p, (size_t)step); p += step; w += step; rem -= step; len -= step;
            }
            continue;
        }
        if (off <= 0 || off > expected - rem || rem < len) return E_PARSE;
        if (off > w) return E_WINDOW;
        if (w + len > PQ_WIN_FLUSH) { if ((rc = flush_window(&st, c, win, &w, &fl))) return rc; if (off > w) return E_WINDOW; }
        uint8_t *dst = win + w;
        if (off >= len) PQ_MEMCPY(dst, dst - off, (size_t)len); else for (int64_t i = 0; i < len; i++) dst[i] = dst[i - off];
        w += len; rem -= len;
    }
    if (rem) return E_PARSE;
    if (w > fl) { int rc = pq_plain_emit_chunk(&st, c, win + fl, w - fl); if (rc) return rc; }
    return pq_plain_emit_finish(&st, c);
}
PQ_CROSS_UNIT int pq_fill_direct_plain(column *c, page *pg, uint8_t *win) {
    if (c->codec == CODEC_UNCOMPRESSED || (pg->type == PAGE_DATA_V2 && !pg->v2_compressed)) {
        plain_emitter st; pq_plain_emitter_init(&st, pg, 0);
        int rc = pq_plain_emit_chunk(&st, c, c->chunk + pg->payload + pg->levels_bytes, pg->uncompressed - pg->levels_bytes);
        return rc ? rc : pq_plain_emit_finish(&st, c);
    }
    int v2 = pg->type == PAGE_DATA_V2;
    const uint8_t *in = c->chunk + pg->payload + (v2 ? pg->levels_bytes : 0);
    int64_t ilen = pg->compressed - (v2 ? pg->levels_bytes : 0), exp = pg->uncompressed - (v2 ? pg->levels_bytes : 0), skip = v2 ? 0 : pg->levels_bytes;
    int rc = stream_snappy_plain(c, pg, in, ilen, exp, skip, win); if (rc != E_WINDOW) return rc;
    uint8_t *full = malloc((size_t)(exp ? exp : 1)); if (!full) return E_MEMORY;
    rc = pq_snappy_decompress(in, ilen, full, exp, exp);
    if (!rc) { plain_emitter st; pq_plain_emitter_init(&st, pg, skip); rc = pq_plain_emit_chunk(&st, c, full, exp); if (!rc) rc = pq_plain_emit_finish(&st, c); }
    free(full); return rc;
}
#endif

#if PQ_UNIT_HOLDS(2)
static int64_t read_zigzag(reader *r) { uint64_t v = read_varint(r); return (int64_t)(v >> 1) ^ -(int64_t)(v & 1); }
static void skip_field(reader *r, int type, int depth);
static void skip_struct(reader *r, int depth) {
    if (depth > 16) { r->bad = 1; return; }
    while (!r->bad) {
        if (r->p >= r->end) { r->bad = 1; return; }
        uint8_t h = *r->p++; if (!h) return;
        if (!(h >> 4)) read_zigzag(r);
        skip_field(r, h & 0x0f, depth + 1);
    }
}
static void skip_field(reader *r, int type, int depth) {
    switch (type) {
    case 1: case 2: return;
    case 3: if (r->p >= r->end) r->bad = 1; else r->p++; return;
    case 4: case 5: case 6: read_varint(r); return;
    case 7: if (r->end - r->p < 8) r->bad = 1; else r->p += 8; return;
    case 8: { uint64_t n = read_varint(r); if ((uint64_t)(r->end - r->p) < n) r->bad = 1; else r->p += n; return; }
    case 9: case 10: {
        if (r->p >= r->end) { r->bad = 1; return; }
        uint8_t h = *r->p++; uint64_t n = (h >> 4) == 15 ? read_varint(r) : (uint64_t)(h >> 4); int et = h & 0x0f;
        for (uint64_t i = 0; i < n && !r->bad; i++) { if (et == 1 || et == 2) { if (r->p >= r->end) r->bad = 1; else r->p++; } else skip_field(r, et, depth + 1); }
        return;
    }
    case 11: {
        uint64_t n = read_varint(r); if (!n) return;
        if (r->p >= r->end) { r->bad = 1; return; }
        uint8_t k = *r->p++; for (uint64_t i = 0; i < n && !r->bad; i++) { skip_field(r, k >> 4, depth + 1); skip_field(r, k & 0x0f, depth + 1); }
        return;
    }
    case 12: skip_struct(r, depth); return;
    default: r->bad = 1;
    }
}
static void read_struct(reader *r, int64_t *values) {
    for (int16_t last = 0; !r->bad;) {
        if (r->p >= r->end) { r->bad = 1; return; }
        uint8_t h = *r->p++; if (!h) return;
        int type = h & 0x0f; int16_t id = (h >> 4) ? (int16_t)(last + (h >> 4)) : (int16_t)read_zigzag(r); last = id;
        if (id >= 1 && id <= 15 && (type == 4 || type == 5 || type == 6)) values[id] = read_zigzag(r);
        else if (id >= 1 && id <= 15 && (type == 1 || type == 2)) values[id] = type == 1;
        else skip_field(r, type, 1);
    }
}
static int rle_def_1bit(const uint8_t *p, const uint8_t *end, int64_t count, uint8_t *present, int64_t *nulls_out) {
    int64_t done = 0, nulls = 0; reader r = {p, end, 0};
    while (done < count) {
        uint64_t h = read_varint(&r); if (r.bad) return E_PARSE;
        if (h & 1) {
            int64_t grps = (int64_t)(h >> 1), tk = count - done; if (r.end - r.p < grps) return E_PARSE;
            if (tk > grps * 8) tk = grps * 8;
            int64_t full = tk >> 3;
            for (int64_t g = 0; g < full; g++, done += 8) {
                uint8_t byte = r.p[g];
                if (byte == 0xff) PQ_MEMSET(present + done, 1, 8);
                else if (!byte) { PQ_MEMSET(present + done, 0, 8); nulls += 8; }
                else for (int b = 0; b < 8; b++) { uint8_t v = (byte >> b) & 1; present[done + b] = v; nulls += !v; }
            }
            for (int b = 0; b < (int)(tk & 7); b++) { uint8_t v = (r.p[full] >> b) & 1; present[done++] = v; nulls += !v; }
            r.p += grps;
        } else {
            int64_t run = (int64_t)(h >> 1), tk = count - done; if (r.end - r.p < 1) return E_PARSE;
            uint8_t val = *r.p++; if (val > 1) return E_PARSE;
            if (tk > run) tk = run;
            PQ_MEMSET(present + done, val, (size_t)tk);
            if (!val) nulls += tk;
            done += tk;
        }
    }
    *nulls_out = nulls; return 0;
}
static int rle_hybrid(const uint8_t *p, const uint8_t *end, int bw, int64_t count, uint32_t *out) {
    if (bw < 0 || bw > 32) return E_PARSE;
    int bpv = (bw + 7) / 8; int64_t done = 0; reader r = {p, end, 0};
    while (done < count) {
        uint64_t h = read_varint(&r); if (r.bad) return E_PARSE;
        if (h & 1) {
            int64_t vals = (int64_t)(h >> 1) * 8, bytes = (int64_t)(h >> 1) * bw; if (r.end - r.p < bytes) return E_PARSE;
            for (int64_t i = 0; i < vals && done < count; i++) {
                uint64_t bit = (uint64_t)i * bw, v = 0;
                for (int b = 0; b < bw; b++) v |= (uint64_t)((r.p[(bit + b) >> 3] >> ((bit + b) & 7)) & 1) << b;
                out[done++] = (uint32_t)v;
            }
            r.p += bytes;
        } else {
            int64_t run = (int64_t)(h >> 1); if (r.end - r.p < bpv) return E_PARSE;
            uint32_t v = 0; for (int b = 0; b < bpv; b++) v |= (uint32_t)r.p[b] << (8 * b); r.p += bpv;
            for (int64_t i = 0; i < run && done < count; i++) out[done++] = v;
        }
    }
    return 0;
}
static const uint8_t *page_bytes(column *c, page *pg, int64_t *len) {
    if (c->codec == CODEC_UNCOMPRESSED || (pg->type == PAGE_DATA_V2 && !pg->v2_compressed)) { *len = pg->compressed; return c->chunk + pg->payload; }
    *len = pg->uncompressed; return c->scratch + pg->slot;
}
static int decompress_page(column *c, page *pg) {
    if (c->codec == CODEC_UNCOMPRESSED || (pg->type == PAGE_DATA_V2 && !pg->v2_compressed)) return pg->compressed == pg->uncompressed ? 0 : E_PARSE;
    int64_t lv = pg->type == PAGE_DATA_V2 ? pg->def_bytes + pg->rep_bytes : 0;
    if (lv > pg->compressed || lv > pg->uncompressed) return E_PARSE;
    if (lv) PQ_MEMCPY(c->scratch + pg->slot, c->chunk + pg->payload, (size_t)lv);
    return pq_snappy_decompress(c->chunk + pg->payload + lv, pg->compressed - lv, c->scratch + pg->slot + lv, pg->uncompressed - lv, pg->uncompressed - lv);
}
static int decode_def_levels(column *c, page *pg, const uint8_t *buf, int64_t len, int64_t *lv_out, int64_t *nulls_out) {
    uint8_t *pr = c->present + pg->first_row; int64_t rows = pg->num_values, nulls = 0;
    if (pg->type == PAGE_DATA_V2) {
        if (pg->rep_bytes != 0 || pg->def_bytes < 0 || pg->def_bytes > len) return E_PARSE;
        if (!c->max_def) PQ_MEMSET(pr, 1, (size_t)rows); else { int rc = rle_def_1bit(buf, buf + pg->def_bytes, rows, pr, &nulls); if (rc) return rc; }
        if (nulls != pg->num_nulls) return E_PARSE;
        *lv_out = pg->def_bytes;
    } else if (!c->max_def) { PQ_MEMSET(pr, 1, (size_t)rows); *lv_out = 0; }
    else {
        if (pg->def_encoding != ENC_RLE || len < 4) return E_PARSE;
        uint32_t dlen = read_u32_le(buf); if ((int64_t)dlen + 4 > len) return E_PARSE;
        int rc = rle_def_1bit(buf + 4, buf + 4 + dlen, rows, pr, &nulls); if (rc) return rc;
        *lv_out = 4 + (int64_t)dlen;
    }
    *nulls_out = nulls; return 0;
}
static int scan_direct_plain_page(column *c, page *pg) {
    int uncomp = c->codec == CODEC_UNCOMPRESSED || (pg->type == PAGE_DATA_V2 && !pg->v2_compressed), rc;
    if (uncomp && pg->compressed != pg->uncompressed) return E_PARSE;
    int64_t levels = 0, nulls = 0;
    if (pg->type == PAGE_DATA_V2) rc = decode_def_levels(c, pg, c->chunk + pg->payload, pg->v2_compressed && pg->compressed < pg->uncompressed ? pg->compressed : pg->uncompressed, &levels, &nulls);
    else if (!c->max_def || uncomp) rc = decode_def_levels(c, pg, c->chunk + pg->payload, pg->uncompressed, &levels, &nulls);
    else {
        if (pg->def_encoding != ENC_RLE || pg->uncompressed < 4) return E_PARSE;
        uint8_t peek[256]; int64_t want = pg->uncompressed < 256 ? pg->uncompressed : 256;
        if ((rc = pq_snappy_decompress(c->chunk + pg->payload, pg->compressed, peek, pg->uncompressed, want))) return rc;
        int64_t need = 4 + (int64_t)read_u32_le(peek); if (need > pg->uncompressed) return E_PARSE;
        if (need <= want) rc = decode_def_levels(c, pg, peek, need, &levels, &nulls);
        else { uint8_t *buf = malloc((size_t)need); if (!buf) return E_MEMORY; rc = pq_snappy_decompress(c->chunk + pg->payload, pg->compressed, buf, pg->uncompressed, need); if (!rc) rc = decode_def_levels(c, pg, buf, need, &levels, &nulls); free(buf); }
    }
    if (rc) return rc;
    int64_t vbytes = pg->uncompressed - levels - 4 * (pg->num_values - nulls); if (vbytes < 0) return E_PARSE;
    pg->levels_bytes = levels; pg->num_nulls = nulls; pg->value_bytes = vbytes; return 0;
}
static int decode_dict_page(column *c, page *pg) {
    int64_t len, levels = 0, nulls = 0; const uint8_t *base = page_bytes(c, pg, &len);
    int rc = decode_def_levels(c, pg, base, len, &levels, &nulls); if (rc) return rc;
    pg->num_nulls = nulls; int64_t n = pg->num_values - nulls;
    if (pg->encoding != ENC_PLAIN_DICTIONARY && pg->encoding != ENC_RLE_DICTIONARY) return E_SHAPE;
    const uint8_t *p = base + levels, *end = base + len; if (!c->dict_at || p >= end) return n ? E_PARSE : 0;
    int bw = *p++; uint32_t *idx = malloc((size_t)(n ? n : 1) * 4u); if (!idx) return E_MEMORY;
    int bad = rle_hybrid(p, end, bw, n, idx); const uint8_t **at = c->value_at + pg->first_value; uint32_t *lens = c->value_len + pg->first_value;
    int64_t bytes = 0;
    for (int64_t i = 0; i < n && !bad; i++) { if (idx[i] >= (uint64_t)c->dict_n) { bad = E_PARSE; break; } at[i] = c->dict_at[idx[i]]; lens[i] = c->dict_len[idx[i]]; bytes += lens[i]; }
    free(idx); pg->value_bytes = bytes; return bad;
}
PQ_CROSS_UNIT int pq_scan_one_page(column *c, page *pg) { if (pg->direct_plain) return scan_direct_plain_page(c, pg); int rc = decompress_page(c, pg); return rc ? rc : decode_dict_page(c, pg); }
void pq_free(column *c) { if (!c) return; free(c->pages); free(c->scratch); free(c->value_at); free(c->value_len); free(c->present); free(c->dict_at); free(c->dict_len); free(c); }
#define PQ_FAIL(rc) do { *code = (rc); pq_free(c); return NULL; } while (0)
column *pq_scan(const uint8_t *chunk, int64_t chunk_len, int64_t n_rows, int32_t codec, int32_t max_def, int32_t threads, int64_t *totals, int32_t *code) {
    *code = E_MEMORY;
    if ((codec != CODEC_UNCOMPRESSED && codec != CODEC_SNAPPY) || max_def < 0 || max_def > 1) { *code = E_SHAPE; return NULL; }
    column *c = calloc(1, sizeof(column)); if (!c) return NULL;
    c->chunk = chunk; c->chunk_len = chunk_len; c->codec = codec; c->max_def = max_def; c->dict_page = -1;
    int64_t cap = 64, scratch = 0, rows = 0, nd_rows = 0, work = 0;
    if (!(c->pages = malloc(sizeof(page) * (size_t)cap))) PQ_FAIL(E_MEMORY);
    reader r = {chunk, chunk + chunk_len, 0};
    while (rows < n_rows) {
        int64_t hdr[16] = {0}, data[16] = {0}, dict[16] = {0}, v2[16] = {0}; int16_t last = 0; v2[7] = 1;
        while (!r.bad) {
            if (r.p >= r.end) { r.bad = 1; break; }
            uint8_t h = *r.p++; if (!h) break;
            int tp = h & 0x0f; int16_t id = (h >> 4) ? (int16_t)(last + (h >> 4)) : (int16_t)read_zigzag(&r); last = id;
            if (id >= 1 && id <= 4 && tp == 5) hdr[id] = read_zigzag(&r);
            else if (id == 5 && tp == 12) read_struct(&r, data);
            else if (id == 7 && tp == 12) read_struct(&r, dict);
            else if (id == 8 && tp == 12) read_struct(&r, v2);
            else skip_field(&r, tp, 1);
        }
        int64_t comp = hdr[3], uncomp = hdr[2];
        if (r.bad || comp < 0 || uncomp < 0 || comp > r.end - r.p) PQ_FAIL(E_PARSE);
        if (c->n_pages == cap) { page *g = realloc(c->pages, sizeof(page) * (size_t)(cap *= 2)); if (!g) PQ_FAIL(E_MEMORY); c->pages = g; }
        page *pg = &c->pages[c->n_pages]; *pg = (page){.type = (int32_t)hdr[1], .payload = r.p - chunk, .compressed = comp, .uncompressed = uncomp};
        if (pg->type == PAGE_DICTIONARY) {
            if (c->dict_page >= 0 || c->n_pages != 0 || (dict[2] != ENC_PLAIN && dict[2] != ENC_PLAIN_DICTIONARY)) PQ_FAIL(E_SHAPE);
            pg->num_values = dict[1]; c->dict_page = c->n_pages;
        } else if (pg->type == PAGE_DATA) { pg->num_values = data[1]; pg->encoding = (int32_t)data[2]; pg->def_encoding = (int32_t)data[3]; }
        else if (pg->type == PAGE_DATA_V2) {
            if (v2[3] != v2[1]) PQ_FAIL(E_SHAPE);
            pg->num_values = v2[1]; pg->num_nulls = v2[2]; pg->encoding = (int32_t)v2[4]; pg->def_bytes = v2[5]; pg->rep_bytes = v2[6]; pg->v2_compressed = (int32_t)v2[7];
        } else { r.p += comp; continue; }
        if (pg->num_values < 0) PQ_FAIL(E_PARSE);
        if (pg->type != PAGE_DICTIONARY && pg->encoding == ENC_PLAIN) { pg->direct_plain = 1; c->direct_mode = 1; work += 64; }
        else {
            if (pg->type != PAGE_DICTIONARY && pg->encoding != ENC_PLAIN_DICTIONARY && pg->encoding != ENC_RLE_DICTIONARY) PQ_FAIL(E_SHAPE);
            pg->slot = scratch;
            if (!(c->codec == CODEC_UNCOMPRESSED || (pg->type == PAGE_DATA_V2 && !pg->v2_compressed))) scratch += uncomp;
            if (pg->type != PAGE_DICTIONARY) { pg->first_value = nd_rows; nd_rows += pg->num_values; work += uncomp; }
        }
        if (pg->type != PAGE_DICTIONARY) { pg->first_row = rows; rows += pg->num_values; }
        c->n_pages++; r.p += comp;
    }
    if (rows != n_rows) PQ_FAIL(E_PARSE);
    c->n_rows = rows;
    if ((scratch > 0 && !(c->scratch = malloc((size_t)scratch))) || !(c->present = malloc((size_t)(rows ? rows : 1)))) PQ_FAIL(E_MEMORY);
    if (c->dict_page >= 0) {
        page *pg = &c->pages[c->dict_page]; int rc = decompress_page(c, pg); if (rc) PQ_FAIL(rc);
        int64_t len; const uint8_t *p = page_bytes(c, pg, &len), *end = p + len; c->dict_n = pg->num_values;
        if (!(c->dict_at = malloc(sizeof(uint8_t *) * (size_t)(c->dict_n ? c->dict_n : 1))) || !(c->dict_len = malloc(4u * (size_t)(c->dict_n ? c->dict_n : 1)))) PQ_FAIL(E_MEMORY);
        for (int64_t i = 0; i < c->dict_n; i++) {
            if (end - p < 4) PQ_FAIL(E_PARSE);
            uint32_t l = read_u32_le(p); p += 4; if ((uint64_t)(end - p) < l) PQ_FAIL(E_PARSE);
            c->dict_at[i] = p; c->dict_len[i] = l; p += l;
        }
    }
    if (nd_rows > 0 && (!(c->value_at = malloc(sizeof(uint8_t *) * (size_t)nd_rows)) || !(c->value_len = malloc(4u * (size_t)nd_rows)))) PQ_FAIL(E_MEMORY);
    c->error = 0;
    if (work < 262144) { for (int64_t i = 0; i < c->n_pages; i++) if (c->pages[i].type != PAGE_DICTIONARY) { int rc = pq_scan_one_page(c, &c->pages[i]); if (rc) PQ_FAIL(rc); } }
    else { if (pq_run_scan_workers(c, threads)) PQ_FAIL(E_MEMORY); if (c->error) PQ_FAIL(c->error); }
    int64_t val = 0, bytes = 0;
    for (int64_t i = 0; i < c->n_pages; i++) if (c->pages[i].type != PAGE_DICTIONARY) { val += c->pages[i].num_values - c->pages[i].num_nulls; bytes += c->pages[i].value_bytes; }
    c->n_values = val; c->n_bytes = bytes; totals[0] = rows; totals[1] = rows - val; totals[2] = bytes; *code = 0; return c;
}
#endif

#if PQ_UNIT_HOLDS(1)
static void *scan_worker(void *arg) {
    column *c = arg;
    for (;;) {
        int64_t i = __atomic_fetch_add(&c->next, 1, __ATOMIC_RELAXED);
        if (i >= c->n_pages || __atomic_load_n(&c->error, __ATOMIC_RELAXED)) return NULL;
        if (c->pages[i].type == PAGE_DICTIONARY) continue;
        int rc = pq_scan_one_page(c, &c->pages[i]); if (rc) __atomic_store_n(&c->error, rc, __ATOMIC_RELAXED);
    }
}
static void *fill_worker(void *arg) {
    column *c = arg; uint8_t *win = c->wins ? c->wins + (size_t)__atomic_fetch_add(&c->next_tid, 1, __ATOMIC_RELAXED) * PQ_WIN_CAP : NULL;
    for (;;) {
        int64_t i = __atomic_fetch_add(&c->next, 1, __ATOMIC_RELAXED);
        if (i >= c->n_pages || __atomic_load_n(&c->error, __ATOMIC_RELAXED)) return NULL;
        page *pg = &c->pages[i]; if (pg->type == PAGE_DICTIONARY) continue;
        if (pg->direct_plain) { int rc = pq_fill_direct_plain(c, pg, win); if (rc) { __atomic_store_n(&c->error, rc, __ATOMIC_RELAXED); return NULL; } continue; }
        int64_t v = pg->first_value, byte = pg->first_byte;
        for (int64_t row = pg->first_row; row < pg->first_row + pg->num_values; row++) {
            if (c->present[row]) { uint32_t l = c->value_len[v]; PQ_MEMCPY(c->data + byte, c->value_at[v], l); byte += l; v++; }
            if (c->offsets64) c->offsets64[row + 1] = byte; else c->offsets32[row + 1] = (int32_t)byte;
        }
    }
}
static int run_workers(column *c, int threads, void *(*work)(void *), int alloc_wins) {
    if (threads < 1) threads = 1;
    if (threads > c->n_pages) threads = (int)(c->n_pages ? c->n_pages : 1);
    pthread_t *ids = malloc(sizeof(pthread_t) * (size_t)threads);
    uint8_t *wins = (alloc_wins && c->direct_mode) ? malloc((size_t)threads * PQ_WIN_CAP) : NULL;
    if (!ids || (alloc_wins && c->direct_mode && !wins)) { free(wins); free(ids); return E_MEMORY; }
    c->wins = wins; __atomic_store_n(&c->next, 0, __ATOMIC_RELAXED); __atomic_store_n(&c->next_tid, 0, __ATOMIC_RELAXED);
    int started = 0; for (; started < threads - 1; started++) if (pthread_create(&ids[started], NULL, work, c)) break;
    work(c); for (int i = 0; i < started; i++) pthread_join(ids[i], NULL);
    free(wins); c->wins = NULL; free(ids); return 0;
}
PQ_CROSS_UNIT int pq_run_scan_workers(column *c, int threads) { return run_workers(c, threads, scan_worker, 0); }
int32_t pq_fill(column *c, void *offsets, int32_t wide, uint8_t *data, uint8_t *validity, int32_t threads) {
    c->offsets32 = wide ? NULL : offsets; c->offsets64 = wide ? offsets : NULL; c->data = data;
    for (int64_t i = 0, byte = 0; i < c->n_pages; i++) if (c->pages[i].type != PAGE_DICTIONARY) { c->pages[i].first_byte = byte; byte += c->pages[i].value_bytes; }
    if (wide) c->offsets64[0] = 0; else c->offsets32[0] = 0;
    __atomic_store_n(&c->error, 0, __ATOMIC_RELAXED);
    if (run_workers(c, threads, fill_worker, 1)) return E_MEMORY;
    int32_t err = __atomic_load_n(&c->error, __ATOMIC_RELAXED); if (err) return err;
    if (validity) for (int64_t row = 0; row < c->n_rows; row++) if (c->present[row]) validity[row >> 3] |= (uint8_t)(1u << (row & 7));
    return 0;
}
#endif

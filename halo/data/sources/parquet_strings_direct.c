/* One BYTE_ARRAY column chunk of a parquet file decoded into Arrow string buffers on several threads: data pages v1
 * and v2, PLAIN and dictionary (PLAIN_DICTIONARY, RLE_DICTIONARY) values, SNAPPY or no compression, a flat column with
 * a definition level of at most 1.
 *
 * In direct mode (direct != 0), PLAIN pages allocate no column-wide scratch buffer: pq_scan reads only each page's
 * Thrift header and (for v1 max_def=1) its tiny definition-level prefix to compute exact value bytes, and pq_fill
 * stream-decompresses each PLAIN page through a 256 KiB L2-resident per-thread sliding window straight into the final
 * Arrow data buffer (falling back to a per-page buffer if a Snappy 4-byte copy references past 64 KiB). Dictionary
 * pages still decompress into a small scratch buffer, and direct == 0 keeps the legacy column-wide scratch path.
 *
 * PQ_UNITS bitmask selects which translation units to emit (0 = whole file); only unit 1 includes pthread.h, and
 * units 2-5 include no system headers at all (compiler predefined fixed-width types + __builtin_memcpy/memmove/memset):
 *   unit 1 (1<<1): thread pool, scan_worker, fill_worker, pq_fill (cold, compiled at -O0)
 *   unit 2 (1<<2): Thrift headers, RLE decoders, Snappy prefix peek, pq_scan, pq_free (cold, compiled at -O0)
 *   unit 3 (1<<3): branchless table-driven L2-windowed Snappy streamer for direct PLAIN pages (-O1)
 *   unit 4 (1<<4): branchless table-driven full-page Snappy decompressor for dict & fallback pages (-O1)
 *   unit 5 (1<<5): streaming PLAIN string-to-Arrow emitter (-O1) */
#ifndef PQ_UNITS
#define PQ_UNITS 0
#endif
#define PQ_UNIT_HOLDS(u) (PQ_UNITS == 0 || ((PQ_UNITS >> (u)) & 1))
#if PQ_UNITS == 0
#define PQ_CROSS_UNIT static
#else
#define PQ_CROSS_UNIT __attribute__((visibility("hidden")))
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
#ifndef NULL
#define NULL ((void *)0)
#endif

#if PQ_UNIT_HOLDS(1)
#include <pthread.h>
#endif

/* Allocator prototypes with glibc attributes so no unit reads stdlib.h (mirrors byte_level_bpe.c). */
void *malloc(size_t size) __attribute__((__nothrow__, __leaf__, __malloc__, __alloc_size__(1), __warn_unused_result__));
void *calloc(size_t count, size_t size)
    __attribute__((__nothrow__, __leaf__, __malloc__, __alloc_size__(1, 2), __warn_unused_result__));
void *realloc(void *pointer, size_t size)
    __attribute__((__nothrow__, __leaf__, __warn_unused_result__, __alloc_size__(2)));
void free(void *pointer) __attribute__((__nothrow__, __leaf__));

#define PQ_MEMCPY  __builtin_memcpy
#define PQ_MEMMOVE __builtin_memmove
#define PQ_MEMSET  __builtin_memset

enum { PAGE_DATA = 0, PAGE_DICTIONARY = 2, PAGE_DATA_V2 = 3 };
enum { ENC_PLAIN = 0, ENC_PLAIN_DICTIONARY = 2, ENC_RLE = 3, ENC_RLE_DICTIONARY = 8 };
enum { CODEC_UNCOMPRESSED = 0, CODEC_SNAPPY = 1 };
enum { E_SHAPE = -1, E_PARSE = -2, E_MEMORY = -3, E_WINDOW = -4 };

/* 64 KiB history covers every Snappy 1-byte (<=2 KiB) and 2-byte (<=64 KiB) copy; 192 KiB active chunk keeps the
 * 256 KiB per-thread window inside a 1 MiB L2 cache while limiting memmove overhead to <1 us per flush. */
#define PQ_WIN_HIST      65536
#define PQ_WIN_CHUNK     196608
#define PQ_WIN_FLUSH     (PQ_WIN_HIST + PQ_WIN_CHUNK)
#define PQ_WIN_CAP       (PQ_WIN_FLUSH + 128)
/* Fast Snappy loop leaves 72 B output slop (max copy length 64 B + 8 B step) and 20 B input slop. */
#define PQ_FAST_OUT_SLOP 72
#define PQ_FAST_IN_SLOP  20

typedef struct {
    int32_t type, encoding, def_encoding, v2_compressed;
    int64_t num_values, num_nulls, payload, compressed, uncompressed, def_bytes, rep_bytes;
    int64_t levels_bytes;               /* uncompressed bytes before values in a direct PLAIN page */
    int64_t slot;                       /* decompressed offset in c->scratch (dict / non-direct pages) */
    int64_t first_row, first_value;     /* first row and first value slot in c->value_at */
    int64_t value_bytes, first_byte;    /* total value bytes of this page and its starting offset in c->data */
    int32_t direct_plain;               /* 1: streamed straight into c->data in pq_fill without c->scratch */
} page;

typedef struct {
    const uint8_t *chunk;
    int64_t chunk_len, codec, max_def;
    page *pages;
    int64_t n_pages, n_rows, n_values, n_bytes, dict_page;
    uint8_t *scratch;
    const uint8_t **value_at;
    uint32_t *value_len;
    uint8_t *present;
    const uint8_t **dict_at;
    uint32_t *dict_len;
    int64_t dict_n;
    int64_t next;
    int32_t error;
    int32_t direct_mode;
    int32_t *offsets32;
    int64_t *offsets64;
    uint8_t *data;
} column;

typedef struct { const uint8_t *p, *end; int bad; } reader;

static inline uint32_t read_u32_le(const uint8_t *p) {
    uint32_t v;
    PQ_MEMCPY(&v, p, 4);
    return v;
}

static inline uint64_t read_varint(reader *r) {
    uint64_t value = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        if (r->p >= r->end) { r->bad = 1; return 0; }
        uint8_t byte = *r->p++;
        value |= (uint64_t)(byte & 0x7f) << shift;
        if (!(byte & 0x80)) return value;
    }
    r->bad = 1;
    return 0;
}

typedef struct {
    int64_t skip;
    int64_t row, row_end;
    int64_t n_vals, vals_done;
    int64_t byte, byte_end;
    int64_t rem;
    int32_t has_nulls, in_str, len_have;
    uint8_t len_buf[4];
} plain_emitter;

/* Cross-unit contracts (static in whole-file builds, hidden across split units). */
PQ_CROSS_UNIT int pq_snappy_decompress(const uint8_t *in, int64_t in_len, uint8_t *out, int64_t out_len);
PQ_CROSS_UNIT int pq_fill_direct_plain(column *c, page *pg, uint8_t *win);
PQ_CROSS_UNIT void pq_plain_emitter_init(plain_emitter *st, page *pg, int64_t skip);
PQ_CROSS_UNIT int pq_plain_emit_chunk(plain_emitter *st, column *c, const uint8_t *src, int64_t avail);
PQ_CROSS_UNIT int pq_plain_emit_finish(plain_emitter *st, column *c);
PQ_CROSS_UNIT int pq_scan_one_page(column *c, page *pg);
PQ_CROSS_UNIT int pq_run_scan_workers(column *c, int threads);

/* Branchless Snappy copy-tag LUT shared by units 3 and 4:
 *   bits 0..6:   length (1..64)
 *   bits 8..10:  extra offset bytes (1, 2, or 4)
 *   bits 12..14: high 3 offset bits for kind==1 ((entry & 0x7000) >> 4 == (tag >> 5) << 8), 0 otherwise. */
#if PQ_UNIT_HOLDS(3) || PQ_UNIT_HOLDS(4)

#define PQ_E1(t) (uint16_t)(((((t) >> 2) & 7) + 4) | (1u << 8) | (((uint16_t)((t) >> 5)) << 12))
#define PQ_E2(t) (uint16_t)((((t) >> 2) + 1) | (2u << 8))
#define PQ_E3(t) (uint16_t)((((t) >> 2) + 1) | (4u << 8))
#define PQ_R4(b) 0, PQ_E1((b) + 1), PQ_E2((b) + 2), PQ_E3((b) + 3)
#define PQ_R16(b) PQ_R4(b), PQ_R4((b) + 4), PQ_R4((b) + 8), PQ_R4((b) + 12)
#define PQ_R64(b) PQ_R16(b), PQ_R16((b) + 16), PQ_R16((b) + 32), PQ_R16((b) + 48)

static const uint16_t snappy_lut[256] = {PQ_R64(0), PQ_R64(64), PQ_R64(128), PQ_R64(192)};
/* Indexed directly by (tag & 3) so offset masking runs in parallel with the snappy_lut[tag] load. */
static const uint32_t snappy_copy_mask[4] = {0u, 0xffu, 0xffffu, 0xffffffffu};

static inline void snappy_copy_slow(uint8_t *dst, const uint8_t *src, int64_t offset, int64_t length) {
    if (offset >= 16) {
        uint8_t *d = dst;
        const uint8_t *s = src;
        int64_t rem = length;
        do {
            PQ_MEMCPY(d, s, 16);
            d += 16;
            s += 16;
            rem -= 16;
        } while (rem > 0);
    } else if (offset >= 8) {
        uint8_t *d = dst;
        const uint8_t *s = src;
        int64_t rem = length;
        do {
            PQ_MEMCPY(d, s, 8);
            d += 8;
            s += 8;
            rem -= 8;
        } while (rem > 0);
    } else if (offset == 1) {
        uint64_t pat = (uint64_t)src[0] * 0x0101010101010101ULL;
        for (int64_t i = 0; i < length; i += 8) PQ_MEMCPY(dst + i, &pat, 8);
    } else {
        int64_t step = offset;
        while (step < 8) step += offset;
        for (int64_t i = 0; i < step; i++) dst[i] = src[i];
        for (int64_t i = step; i < length; i += 8) PQ_MEMCPY(dst + i, dst + i - step, 8);
    }
}

static inline void snappy_literal_fast(uint8_t *dst, const uint8_t *src, int64_t length) {
    uint8_t *d = dst;
    const uint8_t *s = src;
    int64_t rem = length;
    do {
        PQ_MEMCPY(d, s, 16);
        d += 16;
        s += 16;
        rem -= 16;
    } while (rem > 0);
}

#endif /* PQ_UNIT_HOLDS(3) || PQ_UNIT_HOLDS(4) */

/* ==========================================================================
 * UNIT 4: Full-page branchless Snappy decompressor (dictionary & fallback)
 * ========================================================================== */
#if PQ_UNIT_HOLDS(4)

PQ_CROSS_UNIT int pq_snappy_decompress(const uint8_t *in, int64_t in_len, uint8_t *out, int64_t out_len) {
    reader r = {in, in + in_len, 0};
    uint64_t total = read_varint(&r);
    if (r.bad || (int64_t)total != out_len) return E_PARSE;
    const uint8_t *p = r.p, *end = in + in_len;
    int64_t o = 0;
    const uint8_t *in_fast = (end - p > PQ_FAST_IN_SLOP) ? (end - PQ_FAST_IN_SLOP) : p;
    int64_t out_fast = out_len - PQ_FAST_OUT_SLOP;

    while (p < in_fast && o < out_fast) {
        uint8_t tag = *p++;
        if ((tag & 3) == 0) {
            int64_t length = (tag >> 2) + 1;
            if (__builtin_expect(length <= 16, 1)) {
                PQ_MEMCPY(out + o, p, 16);
                p += length;
                o += length;
                continue;
            }
            if (length <= 60) {
                if (end - p < length) return E_PARSE;
                if (end - p >= 64) snappy_literal_fast(out + o, p, length);
                else PQ_MEMCPY(out + o, p, (size_t)length);
                p += length;
                o += length;
                continue;
            }
            int extra = (int)length - 60;
            length = 0;
            for (int i = 0; i < extra; i++) length |= (int64_t)p[i] << (8 * i);
            p += extra;
            length += 1;
            if (end - p < length || out_len - o < length) return E_PARSE;
            PQ_MEMCPY(out + o, p, (size_t)length);
            p += length;
            o += length;
            continue;
        }
        uint16_t e = snappy_lut[tag];
        int64_t length = e & 0x7f;
        int extra = (e >> 8) & 7;
        int64_t offset = ((int64_t)(e & 0x7000) >> 4) | (int64_t)(read_u32_le(p) & snappy_copy_mask[tag & 3]);
        p += extra;
        if (__builtin_expect((uint64_t)(offset - 1) >= (uint64_t)o, 0)) return E_PARSE;
        uint8_t *dst = out + o;
        if (__builtin_expect(offset >= 16 && length <= 16, 1)) PQ_MEMCPY(dst, dst - offset, 16);
        else snappy_copy_slow(dst, dst - offset, offset, length);
        o += length;
    }

    while (p < end) {
        uint8_t tag = *p++;
        int64_t length, offset;
        switch (tag & 3) {
        case 0:
            length = tag >> 2;
            if (length >= 60) {
                int extra = (int)length - 59;
                if (end - p < extra) return E_PARSE;
                length = 0;
                for (int i = 0; i < extra; i++) length |= (int64_t)p[i] << (8 * i);
                p += extra;
            }
            length += 1;
            if (end - p < length || out_len - o < length) return E_PARSE;
            PQ_MEMCPY(out + o, p, (size_t)length);
            p += length;
            o += length;
            continue;
        case 1:
            if (p >= end) return E_PARSE;
            length = ((tag >> 2) & 7) + 4;
            offset = ((int64_t)(tag >> 5) << 8) | *p++;
            break;
        case 2:
            if (end - p < 2) return E_PARSE;
            length = (tag >> 2) + 1;
            offset = (int64_t)p[0] | ((int64_t)p[1] << 8);
            p += 2;
            break;
        default:
            if (end - p < 4) return E_PARSE;
            length = (tag >> 2) + 1;
            offset = (int64_t)read_u32_le(p);
            p += 4;
        }
        if (offset <= 0 || offset > o || out_len - o < length) return E_PARSE;
        uint8_t *dst = out + o;
        const uint8_t *src = dst - offset;
        if (offset >= length) PQ_MEMCPY(dst, src, (size_t)length);
        else for (int64_t i = 0; i < length; i++) dst[i] = src[i];
        o += length;
    }
    return o == out_len ? 0 : E_PARSE;
}

#endif /* PQ_UNIT_HOLDS(4) */

/* ==========================================================================
 * UNIT 5: Streaming PLAIN string-to-Arrow emitter
 * ========================================================================== */
#if PQ_UNIT_HOLDS(5)

static inline void emit_offset(column *c, int64_t row, int64_t byte) {
    if (c->offsets64) c->offsets64[row + 1] = byte;
    else c->offsets32[row + 1] = (int32_t)byte;
}

PQ_CROSS_UNIT int pq_plain_emit_chunk(plain_emitter *st, column *c, const uint8_t *src, int64_t avail) {
    if (st->skip > 0) {
        int64_t take = avail < st->skip ? avail : st->skip;
        src += take;
        avail -= take;
        st->skip -= take;
    }
    uint8_t *data = c->data;
    const uint8_t *present = c->present;
    while (avail > 0) {
        if (st->in_str) {
            int64_t take = avail < st->rem ? avail : st->rem;
            if (st->byte + take > st->byte_end) return E_PARSE;
            PQ_MEMCPY(data + st->byte, src, (size_t)take);
            src += take;
            avail -= take;
            st->byte += take;
            st->rem -= take;
            if (st->rem == 0) {
                emit_offset(c, st->row, st->byte);
                st->row++;
                st->vals_done++;
                st->in_str = 0;
            }
            continue;
        }
        if (st->vals_done >= st->n_vals) return E_PARSE;
        uint32_t slen;
        if (st->len_have == 0 && avail >= 4) {
            slen = read_u32_le(src);
            src += 4;
            avail -= 4;
        } else {
            while (st->len_have < 4 && avail > 0) {
                st->len_buf[st->len_have++] = *src++;
                avail--;
            }
            if (st->len_have < 4) break;
            slen = read_u32_le(st->len_buf);
            st->len_have = 0;
        }
        if (st->has_nulls) {
            while (st->row < st->row_end && !present[st->row]) {
                emit_offset(c, st->row, st->byte);
                st->row++;
            }
        }
        if (st->row >= st->row_end) return E_PARSE;
        if (st->byte + (int64_t)slen > st->byte_end) return E_PARSE;
        if ((int64_t)slen <= avail) {
            if (slen) PQ_MEMCPY(data + st->byte, src, slen);
            src += slen;
            avail -= slen;
            st->byte += slen;
            emit_offset(c, st->row, st->byte);
            st->row++;
            st->vals_done++;
        } else {
            if (avail) PQ_MEMCPY(data + st->byte, src, (size_t)avail);
            st->byte += avail;
            st->rem = (int64_t)slen - avail;
            st->in_str = 1;
            avail = 0;
        }
    }
    return 0;
}

PQ_CROSS_UNIT int pq_plain_emit_finish(plain_emitter *st, column *c) {
    if (st->skip != 0 || st->in_str || st->len_have != 0 || st->vals_done != st->n_vals || st->byte != st->byte_end)
        return E_PARSE;
    while (st->row < st->row_end) {
        if (c->present[st->row]) return E_PARSE;
        emit_offset(c, st->row, st->byte);
        st->row++;
    }
    return 0;
}

PQ_CROSS_UNIT void pq_plain_emitter_init(plain_emitter *st, page *pg, int64_t skip) {
    st->skip = skip;
    st->row = pg->first_row;
    st->row_end = pg->first_row + pg->num_values;
    st->n_vals = pg->num_values - pg->num_nulls;
    st->vals_done = 0;
    st->byte = pg->first_byte;
    st->byte_end = pg->first_byte + pg->value_bytes;
    st->rem = 0;
    st->has_nulls = pg->num_nulls > 0;
    st->in_str = 0;
    st->len_have = 0;
}

#endif /* PQ_UNIT_HOLDS(5) */

/* ==========================================================================
 * UNIT 3: L2-windowed streaming Snappy decoder for direct PLAIN pages
 * ========================================================================== */
#if PQ_UNIT_HOLDS(3)

static int flush_window(plain_emitter *st, column *c, uint8_t *win, int64_t *w_ptr, int64_t *flushed_ptr) {
    int64_t w = *w_ptr, flushed = *flushed_ptr;
    if (w > flushed) {
        int rc = pq_plain_emit_chunk(st, c, win + flushed, w - flushed);
        if (rc) return rc;
    }
    int64_t keep = w < PQ_WIN_HIST ? w : PQ_WIN_HIST;
    if (keep && w > keep) PQ_MEMMOVE(win, win + w - keep, (size_t)keep);
    *w_ptr = keep;
    *flushed_ptr = keep;
    return 0;
}

static int stream_snappy_plain(column *c, page *pg, const uint8_t *in, int64_t in_len, int64_t expected_out,
                               int64_t skip, uint8_t *win) {
    reader r = {in, in + in_len, 0};
    uint64_t total = read_varint(&r);
    if (r.bad || (int64_t)total != expected_out) return E_PARSE;
    const uint8_t *p = r.p, *end = in + in_len;
    const uint8_t *in_fast = (end - p > PQ_FAST_IN_SLOP) ? (end - PQ_FAST_IN_SLOP) : p;

    plain_emitter st;
    pq_plain_emitter_init(&st, pg, skip);
    int64_t w = 0, flushed = 0, total_out = 0;
    const int64_t w_fast = PQ_WIN_FLUSH - PQ_FAST_OUT_SLOP;

    while (p < end) {
        int64_t out_rem = expected_out - total_out;
        while (p < in_fast && w < w_fast && out_rem > PQ_FAST_OUT_SLOP) {
            uint8_t tag = *p++;
            if ((tag & 3) == 0) {
                int64_t length = (tag >> 2) + 1;
                if (__builtin_expect(length <= 16, 1)) {
                    PQ_MEMCPY(win + w, p, 16);
                    p += length;
                    w += length;
                    out_rem -= length;
                    continue;
                }
                if (length <= 60) {
                    if (end - p < length) return E_PARSE;
                    if (end - p >= 64) snappy_literal_fast(win + w, p, length);
                    else PQ_MEMCPY(win + w, p, (size_t)length);
                    p += length;
                    w += length;
                    out_rem -= length;
                    continue;
                }
                p--;
                break;
            }
            uint16_t e = snappy_lut[tag];
            int64_t length = e & 0x7f;
            int extra = (e >> 8) & 7;
            int64_t offset = ((int64_t)(e & 0x7000) >> 4) | (int64_t)(read_u32_le(p) & snappy_copy_mask[tag & 3]);
            p += extra;
            if (__builtin_expect((uint64_t)(offset - 1) >= (uint64_t)w, 0)) {
                int64_t produced = expected_out - out_rem;
                return (offset <= 0 || offset > produced) ? E_PARSE : E_WINDOW;
            }
            uint8_t *dst = win + w;
            if (__builtin_expect(offset >= 16 && length <= 16, 1)) PQ_MEMCPY(dst, dst - offset, 16);
            else snappy_copy_slow(dst, dst - offset, offset, length);
            w += length;
            out_rem -= length;
        }
        total_out = expected_out - out_rem;
        if (w >= w_fast) {
            int rc = flush_window(&st, c, win, &w, &flushed);
            if (rc) return rc;
            if (p < in_fast && expected_out - total_out > PQ_FAST_OUT_SLOP && ((*p & 3) || (*p >> 2) < 60)) continue;
        }
        if (p >= end) break;

        uint8_t tag = *p++;
        int64_t length, offset;
        switch (tag & 3) {
        case 0:
            length = tag >> 2;
            if (length >= 60) {
                int extra = (int)length - 59;
                if (end - p < extra) return E_PARSE;
                length = 0;
                for (int i = 0; i < extra; i++) length |= (int64_t)p[i] << (8 * i);
                p += extra;
            }
            length += 1;
            if (end - p < length || expected_out - total_out < length) return E_PARSE;
            while (length > 0) {
                if (w >= PQ_WIN_FLUSH) {
                    int rc = flush_window(&st, c, win, &w, &flushed);
                    if (rc) return rc;
                }
                int64_t room = PQ_WIN_FLUSH - w;
                int64_t step = length < room ? length : room;
                PQ_MEMCPY(win + w, p, (size_t)step);
                p += step;
                w += step;
                total_out += step;
                length -= step;
            }
            continue;
        case 1:
            if (p >= end) return E_PARSE;
            length = ((tag >> 2) & 7) + 4;
            offset = ((int64_t)(tag >> 5) << 8) | *p++;
            break;
        case 2:
            if (end - p < 2) return E_PARSE;
            length = (tag >> 2) + 1;
            offset = (int64_t)p[0] | ((int64_t)p[1] << 8);
            p += 2;
            break;
        default:
            if (end - p < 4) return E_PARSE;
            length = (tag >> 2) + 1;
            offset = (int64_t)read_u32_le(p);
            p += 4;
        }
        if (offset <= 0 || offset > total_out || expected_out - total_out < length) return E_PARSE;
        if (offset > w) return E_WINDOW;
        if (w + length > PQ_WIN_FLUSH) {
            int rc = flush_window(&st, c, win, &w, &flushed);
            if (rc) return rc;
            if (offset > w) return E_WINDOW;
        }
        uint8_t *dst = win + w;
        const uint8_t *src = dst - offset;
        if (offset >= length) PQ_MEMCPY(dst, src, (size_t)length);
        else for (int64_t i = 0; i < length; i++) dst[i] = src[i];
        w += length;
        total_out += length;
    }
    if (total_out != expected_out) return E_PARSE;
    if (w > flushed) {
        int rc = pq_plain_emit_chunk(&st, c, win + flushed, w - flushed);
        if (rc) return rc;
    }
    return pq_plain_emit_finish(&st, c);
}

PQ_CROSS_UNIT int pq_fill_direct_plain(column *c, page *pg, uint8_t *win) {
    int uncompressed = c->codec == CODEC_UNCOMPRESSED || (pg->type == PAGE_DATA_V2 && !pg->v2_compressed);
    if (uncompressed) {
        plain_emitter st;
        pq_plain_emitter_init(&st, pg, 0);
        int rc = pq_plain_emit_chunk(&st, c, c->chunk + pg->payload + pg->levels_bytes,
                                     pg->uncompressed - pg->levels_bytes);
        return rc ? rc : pq_plain_emit_finish(&st, c);
    }
    const uint8_t *in;
    int64_t in_len, expected_out, skip;
    if (pg->type == PAGE_DATA_V2) {
        in = c->chunk + pg->payload + pg->levels_bytes;
        in_len = pg->compressed - pg->levels_bytes;
        expected_out = pg->uncompressed - pg->levels_bytes;
        skip = 0;
    } else {
        in = c->chunk + pg->payload;
        in_len = pg->compressed;
        expected_out = pg->uncompressed;
        skip = pg->levels_bytes;
    }
    int rc = stream_snappy_plain(c, pg, in, in_len, expected_out, skip, win);
    if (rc != E_WINDOW) return rc;
    uint8_t *full = malloc((size_t)(expected_out ? expected_out : 1));
    if (!full) return E_MEMORY;
    rc = pq_snappy_decompress(in, in_len, full, expected_out);
    if (!rc) {
        plain_emitter st;
        pq_plain_emitter_init(&st, pg, skip);
        rc = pq_plain_emit_chunk(&st, c, full, expected_out);
        if (!rc) rc = pq_plain_emit_finish(&st, c);
    }
    free(full);
    return rc;
}

#endif /* PQ_UNIT_HOLDS(3) */

/* ==========================================================================
 * UNIT 2: Thrift headers, RLE decoders, Snappy peek, pq_scan, pq_free
 * ========================================================================== */
#if PQ_UNIT_HOLDS(2)

static int64_t read_zigzag(reader *r) {
    uint64_t v = read_varint(r);
    return (int64_t)(v >> 1) ^ -(int64_t)(v & 1);
}

static void skip_field(reader *r, int type, int depth);

static void skip_struct(reader *r, int depth) {
    if (depth > 16) { r->bad = 1; return; }
    while (!r->bad) {
        if (r->p >= r->end) { r->bad = 1; return; }
        uint8_t header = *r->p++;
        if (header == 0) return;
        if ((header >> 4) == 0) read_zigzag(r);
        skip_field(r, header & 0x0f, depth + 1);
    }
}

static void skip_field(reader *r, int type, int depth) {
    switch (type) {
    case 1: case 2: return;
    case 3: if (r->p >= r->end) r->bad = 1; else r->p++; return;
    case 4: case 5: case 6: read_varint(r); return;
    case 7: if (r->end - r->p < 8) r->bad = 1; else r->p += 8; return;
    case 8: {
        uint64_t n = read_varint(r);
        if ((uint64_t)(r->end - r->p) < n) r->bad = 1; else r->p += n;
        return;
    }
    case 9: case 10: {
        if (r->p >= r->end) { r->bad = 1; return; }
        uint8_t header = *r->p++;
        uint64_t n = header >> 4;
        if (n == 15) n = read_varint(r);
        for (uint64_t i = 0; i < n && !r->bad; i++) {
            if ((header & 0x0f) == 1 || (header & 0x0f) == 2) { if (r->p >= r->end) r->bad = 1; else r->p++; }
            else skip_field(r, header & 0x0f, depth + 1);
        }
        return;
    }
    case 11: {
        uint64_t n = read_varint(r);
        if (n == 0) return;
        if (r->p >= r->end) { r->bad = 1; return; }
        uint8_t kinds = *r->p++;
        for (uint64_t i = 0; i < n && !r->bad; i++) {
            skip_field(r, kinds >> 4, depth + 1);
            skip_field(r, kinds & 0x0f, depth + 1);
        }
        return;
    }
    case 12: skip_struct(r, depth); return;
    default: r->bad = 1;
    }
}

static void read_struct(reader *r, int64_t *values, int want_struct, int64_t *nested) {
    int16_t last = 0;
    while (!r->bad) {
        if (r->p >= r->end) { r->bad = 1; return; }
        uint8_t header = *r->p++;
        if (header == 0) return;
        int type = header & 0x0f;
        int16_t id = (header >> 4) ? (int16_t)(last + (header >> 4)) : (int16_t)read_zigzag(r);
        last = id;
        if (id >= 1 && id <= 15 && (type == 5 || type == 6 || type == 4)) values[id] = read_zigzag(r);
        else if (id >= 1 && id <= 15 && (type == 1 || type == 2)) values[id] = type == 1;
        else if (type == 12 && id == want_struct && nested) read_struct(r, nested, 0, NULL);
        else skip_field(r, type, 1);
    }
}

/* Decompresses only the first `need` bytes of a Snappy stream (validating header == out_len) for v1 def levels. */
static int snappy_peek(const uint8_t *in, int64_t in_len, uint8_t *out, int64_t out_len, int64_t need) {
    reader r = {in, in + in_len, 0};
    uint64_t total = read_varint(&r);
    if (r.bad || (int64_t)total != out_len || need > out_len) return E_PARSE;
    const uint8_t *p = r.p, *end = in + in_len;
    int64_t o = 0;
    while (o < need && p < end) {
        uint8_t tag = *p++;
        int64_t length, offset;
        switch (tag & 3) {
        case 0:
            length = tag >> 2;
            if (length >= 60) {
                int extra = (int)length - 59;
                if (end - p < extra) return E_PARSE;
                length = 0;
                for (int i = 0; i < extra; i++) length |= (int64_t)p[i] << (8 * i);
                p += extra;
            }
            length += 1;
            if (end - p < length || out_len - o < length) return E_PARSE;
            int64_t copy = need - o;
            if (copy > length) copy = length;
            PQ_MEMCPY(out + o, p, (size_t)copy);
            p += length;
            o += copy;
            continue;
        case 1:
            if (p >= end) return E_PARSE;
            length = ((tag >> 2) & 7) + 4;
            offset = ((int64_t)(tag >> 5) << 8) | *p++;
            break;
        case 2:
            if (end - p < 2) return E_PARSE;
            length = (tag >> 2) + 1;
            offset = (int64_t)p[0] | ((int64_t)p[1] << 8);
            p += 2;
            break;
        default:
            if (end - p < 4) return E_PARSE;
            length = (tag >> 2) + 1;
            offset = (int64_t)read_u32_le(p);
            p += 4;
        }
        if (offset <= 0 || offset > o || out_len - o < length) return E_PARSE;
        int64_t copy = need - o;
        if (copy > length) copy = length;
        uint8_t *dst = out + o;
        const uint8_t *src = dst - offset;
        for (int64_t i = 0; i < copy; i++) dst[i] = src[i];
        o += copy;
    }
    return o >= need ? 0 : E_PARSE;
}

/* Zero-malloc 1-bit RLE / bit-packed hybrid decoder straight into uint8_t present[0..count-1]. */
static int rle_def_1bit(const uint8_t *p, const uint8_t *end, int64_t count, uint8_t *present, int64_t *nulls_out) {
    int64_t done = 0, nulls = 0;
    reader r = {p, end, 0};
    while (done < count) {
        uint64_t header = read_varint(&r);
        if (r.bad) return E_PARSE;
        if (header & 1) {
            int64_t groups = (int64_t)(header >> 1);
            int64_t values = groups * 8;
            if (r.end - r.p < groups) return E_PARSE;
            int64_t take = count - done;
            if (take > values) take = values;
            int64_t full = take >> 3;
            for (int64_t g = 0; g < full; g++) {
                uint8_t byte = r.p[g];
                if (byte == 0xff) {
                    PQ_MEMSET(present + done, 1, 8);
                } else if (byte == 0) {
                    PQ_MEMSET(present + done, 0, 8);
                    nulls += 8;
                } else {
                    for (int b = 0; b < 8; b++) {
                        uint8_t v = (byte >> b) & 1;
                        present[done + b] = v;
                        nulls += !v;
                    }
                }
                done += 8;
            }
            if (take & 7) {
                uint8_t byte = r.p[full];
                int rem = (int)(take & 7);
                for (int b = 0; b < rem; b++) {
                    uint8_t v = (byte >> b) & 1;
                    present[done + b] = v;
                    nulls += !v;
                }
                done += rem;
            }
            r.p += groups;
        } else {
            int64_t run = (int64_t)(header >> 1);
            if (r.end - r.p < 1) return E_PARSE;
            uint8_t value = *r.p++;
            if (value > 1) return E_PARSE;
            int64_t take = count - done;
            if (take > run) take = run;
            PQ_MEMSET(present + done, value, (size_t)take);
            if (!value) nulls += take;
            done += take;
        }
    }
    *nulls_out = nulls;
    return 0;
}

static int rle_hybrid(const uint8_t *p, const uint8_t *end, int bit_width, int64_t count, uint32_t *out) {
    if (bit_width < 0 || bit_width > 32) return E_PARSE;
    int bytes_per_value = (bit_width + 7) / 8;
    int64_t done = 0;
    reader r = {p, end, 0};
    while (done < count) {
        uint64_t header = read_varint(&r);
        if (r.bad) return E_PARSE;
        if (header & 1) {
            int64_t values = (int64_t)(header >> 1) * 8;
            int64_t bytes = (int64_t)(header >> 1) * bit_width;
            if (r.end - r.p < bytes) return E_PARSE;
            for (int64_t i = 0; i < values && done < count; i++) {
                uint64_t bit = (uint64_t)i * bit_width, value = 0;
                for (int b = 0; b < bit_width; b++) {
                    uint64_t at = bit + b;
                    value |= (uint64_t)((r.p[at >> 3] >> (at & 7)) & 1) << b;
                }
                out[done++] = (uint32_t)value;
            }
            r.p += bytes;
        } else {
            int64_t run = (int64_t)(header >> 1);
            if (r.end - r.p < bytes_per_value) return E_PARSE;
            uint32_t value = 0;
            for (int b = 0; b < bytes_per_value; b++) value |= (uint32_t)r.p[b] << (8 * b);
            r.p += bytes_per_value;
            for (int64_t i = 0; i < run && done < count; i++) out[done++] = value;
        }
    }
    return 0;
}

static const uint8_t *page_bytes(column *c, page *pg, int64_t *len) {
    if (pg->type == PAGE_DATA_V2 && !pg->v2_compressed) { *len = pg->compressed; return c->chunk + pg->payload; }
    if (c->codec == CODEC_UNCOMPRESSED) { *len = pg->compressed; return c->chunk + pg->payload; }
    *len = pg->uncompressed;
    return c->scratch + pg->slot;
}

static int decompress_page(column *c, page *pg) {
    if (c->codec == CODEC_UNCOMPRESSED) return pg->compressed == pg->uncompressed ? 0 : E_PARSE;
    if (pg->type == PAGE_DATA_V2) {
        int64_t levels = pg->def_bytes + pg->rep_bytes;
        if (!pg->v2_compressed) return pg->compressed == pg->uncompressed ? 0 : E_PARSE;
        if (levels > pg->compressed || levels > pg->uncompressed) return E_PARSE;
        PQ_MEMCPY(c->scratch + pg->slot, c->chunk + pg->payload, (size_t)levels);
        return pq_snappy_decompress(c->chunk + pg->payload + levels, pg->compressed - levels,
                                    c->scratch + pg->slot + levels, pg->uncompressed - levels);
    }
    return pq_snappy_decompress(c->chunk + pg->payload, pg->compressed, c->scratch + pg->slot, pg->uncompressed);
}

static int64_t plain_values(const uint8_t *p, const uint8_t *end, int64_t n, const uint8_t **at, uint32_t *len) {
    int64_t total = 0;
    for (int64_t i = 0; i < n; i++) {
        if (end - p < 4) return E_PARSE;
        uint32_t length = read_u32_le(p);
        p += 4;
        if ((uint64_t)(end - p) < length) return E_PARSE;
        at[i] = p;
        len[i] = length;
        p += length;
        total += length;
    }
    return total;
}

static int scan_direct_plain_page(column *c, page *pg) {
    int64_t rows = pg->num_values, nulls = 0;
    uint8_t *present = c->present + pg->first_row;
    int uncompressed = c->codec == CODEC_UNCOMPRESSED || (pg->type == PAGE_DATA_V2 && !pg->v2_compressed);
    if (uncompressed && pg->compressed != pg->uncompressed) return E_PARSE;
    if (pg->type == PAGE_DATA_V2) {
        if (pg->rep_bytes != 0 || pg->def_bytes < 0 || pg->def_bytes + pg->rep_bytes > pg->uncompressed)
            return E_PARSE;
        if (pg->v2_compressed && pg->def_bytes + pg->rep_bytes > pg->compressed) return E_PARSE;
        if (c->max_def == 0) {
            PQ_MEMSET(present, 1, (size_t)rows);
        } else {
            int rc = rle_def_1bit(c->chunk + pg->payload, c->chunk + pg->payload + pg->def_bytes, rows, present,
                                  &nulls);
            if (rc) return rc;
            if (nulls != pg->num_nulls) return E_PARSE;
        }
        pg->levels_bytes = pg->def_bytes + pg->rep_bytes;
    } else if (c->max_def == 0) {
        PQ_MEMSET(present, 1, (size_t)rows);
        pg->levels_bytes = 0;
    } else {
        if (pg->def_encoding != ENC_RLE || pg->uncompressed < 4) return E_PARSE;
        if (uncompressed) {
            const uint8_t *p = c->chunk + pg->payload;
            uint32_t def_len = read_u32_le(p);
            if ((int64_t)def_len + 4 > pg->uncompressed) return E_PARSE;
            int rc = rle_def_1bit(p + 4, p + 4 + def_len, rows, present, &nulls);
            if (rc) return rc;
            pg->levels_bytes = 4 + (int64_t)def_len;
        } else {
            uint8_t peek[256];
            int64_t want = pg->uncompressed < 256 ? pg->uncompressed : 256;
            int rc = snappy_peek(c->chunk + pg->payload, pg->compressed, peek, pg->uncompressed, want);
            if (rc) return rc;
            uint32_t def_len = read_u32_le(peek);
            int64_t levels_bytes = 4 + (int64_t)def_len;
            if (levels_bytes > pg->uncompressed) return E_PARSE;
            if (levels_bytes <= want) {
                rc = rle_def_1bit(peek + 4, peek + levels_bytes, rows, present, &nulls);
            } else {
                uint8_t *buf = malloc((size_t)levels_bytes);
                if (!buf) return E_MEMORY;
                rc = snappy_peek(c->chunk + pg->payload, pg->compressed, buf, pg->uncompressed, levels_bytes);
                if (!rc) rc = rle_def_1bit(buf + 4, buf + levels_bytes, rows, present, &nulls);
                free(buf);
            }
            if (rc) return rc;
            pg->levels_bytes = levels_bytes;
        }
    }
    int64_t n = rows - nulls;
    int64_t vbytes = pg->uncompressed - pg->levels_bytes - 4 * n;
    if (vbytes < 0) return E_PARSE;
    pg->num_nulls = nulls;
    pg->value_bytes = vbytes;
    return 0;
}

static int decode_data_page(column *c, page *pg) {
    int64_t len;
    const uint8_t *p = page_bytes(c, pg, &len), *end = p + len;
    int64_t rows = pg->num_values, nulls = 0;
    uint8_t *present = c->present + pg->first_row;
    if (pg->type == PAGE_DATA_V2 && (pg->rep_bytes != 0 || pg->def_bytes + pg->rep_bytes > len)) return E_PARSE;
    if (c->max_def == 0) {
        PQ_MEMSET(present, 1, (size_t)rows);
        if (pg->type == PAGE_DATA_V2) p += pg->def_bytes;
    } else {
        const uint8_t *levels_end;
        if (pg->type == PAGE_DATA_V2) {
            if (pg->def_bytes > len) return E_PARSE;
            levels_end = p + pg->def_bytes;
        } else {
            if (pg->def_encoding != ENC_RLE || end - p < 4) return E_PARSE;
            uint32_t n = read_u32_le(p);
            p += 4;
            if ((uint64_t)(end - p) < n) return E_PARSE;
            levels_end = p + n;
        }
        int bad = rle_def_1bit(p, levels_end, rows, present, &nulls);
        if (bad) return bad;
        p = levels_end;
    }
    int64_t n = rows - nulls;
    if (pg->type == PAGE_DATA_V2 && pg->num_nulls != nulls) return E_PARSE;
    pg->num_nulls = nulls;
    const uint8_t **at = c->value_at + pg->first_value;
    uint32_t *lens = c->value_len + pg->first_value;
    if (pg->encoding == ENC_PLAIN) {
        int64_t bytes = plain_values(p, end, n, at, lens);
        if (bytes < 0) return (int)bytes;
        pg->value_bytes = bytes;
        return 0;
    }
    if (pg->encoding != ENC_PLAIN_DICTIONARY && pg->encoding != ENC_RLE_DICTIONARY) return E_SHAPE;
    if (!c->dict_at || p >= end) return n ? E_PARSE : 0;
    int bit_width = *p++;
    uint32_t *indices = malloc((size_t)(n ? n : 1) * sizeof(uint32_t));
    if (!indices) return E_MEMORY;
    int bad = rle_hybrid(p, end, bit_width, n, indices);
    int64_t bytes = 0;
    for (int64_t i = 0; i < n && !bad; i++) {
        if (indices[i] >= (uint64_t)c->dict_n) { bad = E_PARSE; break; }
        at[i] = c->dict_at[indices[i]];
        lens[i] = c->dict_len[indices[i]];
        bytes += lens[i];
    }
    free(indices);
    pg->value_bytes = bytes;
    return bad;
}

PQ_CROSS_UNIT int pq_scan_one_page(column *c, page *pg) {
    if (pg->direct_plain) return scan_direct_plain_page(c, pg);
    int rc = decompress_page(c, pg);
    return rc ? rc : decode_data_page(c, pg);
}

void pq_free(column *c) {
    if (!c) return;
    free(c->pages); free(c->scratch); free(c->value_at); free(c->value_len); free(c->present);
    free(c->dict_at); free(c->dict_len);
    free(c);
}

column *pq_scan(const uint8_t *chunk, int64_t chunk_len, int64_t n_rows, int32_t codec, int32_t max_def,
                int32_t threads, int32_t direct, int64_t *totals, int32_t *code) {
    *code = E_MEMORY;
    if ((codec != CODEC_UNCOMPRESSED && codec != CODEC_SNAPPY) || max_def < 0 || max_def > 1) {
        *code = E_SHAPE;
        return NULL;
    }
    column *c = calloc(1, sizeof(column));
    if (!c) return NULL;
    c->chunk = chunk; c->chunk_len = chunk_len; c->codec = codec; c->max_def = max_def; c->dict_page = -1;
    int64_t capacity = 64, scratch = 0, rows = 0, non_direct_rows = 0, scan_work = 0;
    c->pages = malloc(sizeof(page) * (size_t)capacity);
    if (!c->pages) { pq_free(c); return NULL; }
    reader r = {chunk, chunk + chunk_len, 0};
    while (rows < n_rows) {
        int64_t header[16] = {0}, data[16] = {0}, dict[16] = {0}, v2[16] = {0};
        int16_t last = 0;
        v2[7] = 1;
        while (!r.bad) {
            if (r.p >= r.end) { r.bad = 1; break; }
            uint8_t h = *r.p++;
            if (h == 0) break;
            int type = h & 0x0f;
            int16_t id = (h >> 4) ? (int16_t)(last + (h >> 4)) : (int16_t)read_zigzag(&r);
            last = id;
            if (id >= 1 && id <= 4 && type == 5) header[id] = read_zigzag(&r);
            else if (id == 5 && type == 12) read_struct(&r, data, 0, NULL);
            else if (id == 7 && type == 12) read_struct(&r, dict, 0, NULL);
            else if (id == 8 && type == 12) read_struct(&r, v2, 0, NULL);
            else skip_field(&r, type, 1);
        }
        if (r.bad) { *code = E_PARSE; pq_free(c); return NULL; }
        int64_t compressed = header[3], uncompressed = header[2];
        if (compressed < 0 || uncompressed < 0 || compressed > r.end - r.p) { *code = E_PARSE; pq_free(c); return NULL; }
        if (c->n_pages == capacity) {
            page *grown = realloc(c->pages, sizeof(page) * (size_t)(capacity *= 2));
            if (!grown) { pq_free(c); return NULL; }
            c->pages = grown;
        }
        page *pg = &c->pages[c->n_pages];
        PQ_MEMSET(pg, 0, sizeof *pg);
        pg->type = (int32_t)header[1];
        pg->payload = r.p - chunk;
        pg->compressed = compressed;
        pg->uncompressed = uncompressed;
        if (pg->type == PAGE_DICTIONARY) {
            if (c->dict_page >= 0 || c->n_pages != 0) { *code = E_SHAPE; pq_free(c); return NULL; }
            if (dict[2] != ENC_PLAIN && dict[2] != ENC_PLAIN_DICTIONARY) { *code = E_SHAPE; pq_free(c); return NULL; }
            pg->num_values = dict[1];
            c->dict_page = c->n_pages;
        } else if (pg->type == PAGE_DATA) {
            pg->num_values = data[1]; pg->encoding = (int32_t)data[2]; pg->def_encoding = (int32_t)data[3];
        } else if (pg->type == PAGE_DATA_V2) {
            pg->num_values = v2[1]; pg->num_nulls = v2[2]; pg->encoding = (int32_t)v2[4];
            pg->def_bytes = v2[5]; pg->rep_bytes = v2[6]; pg->v2_compressed = (int32_t)v2[7];
            if (v2[3] != v2[1]) { *code = E_SHAPE; pq_free(c); return NULL; }
        } else {
            r.p += compressed;
            continue;
        }
        if (pg->num_values < 0) { *code = E_PARSE; pq_free(c); return NULL; }
        if (direct && pg->type != PAGE_DICTIONARY && pg->encoding == ENC_PLAIN) {
            pg->direct_plain = 1;
            c->direct_mode = 1;
            scan_work += 64;
        } else {
            int stored = !(c->codec == CODEC_UNCOMPRESSED || (pg->type == PAGE_DATA_V2 && !pg->v2_compressed));
            pg->slot = scratch;
            if (stored) scratch += uncompressed;
            if (pg->type != PAGE_DICTIONARY) {
                pg->first_value = non_direct_rows;
                non_direct_rows += pg->num_values;
                scan_work += uncompressed;
            }
        }
        if (pg->type != PAGE_DICTIONARY) { pg->first_row = rows; rows += pg->num_values; }
        c->n_pages++;
        r.p += compressed;
    }
    if (rows != n_rows) { *code = E_PARSE; pq_free(c); return NULL; }
    c->n_rows = rows;
    if (scratch > 0) {
        c->scratch = malloc((size_t)scratch);
        if (!c->scratch) { pq_free(c); return NULL; }
    }
    c->present = malloc((size_t)(rows ? rows : 1));
    if (!c->present) { pq_free(c); return NULL; }
    if (c->dict_page >= 0) {
        page *pg = &c->pages[c->dict_page];
        int rc = decompress_page(c, pg);
        if (rc) { *code = rc; pq_free(c); return NULL; }
        int64_t len;
        const uint8_t *p = page_bytes(c, pg, &len);
        c->dict_n = pg->num_values;
        c->dict_at = malloc(sizeof(uint8_t *) * (size_t)(c->dict_n ? c->dict_n : 1));
        c->dict_len = malloc(sizeof(uint32_t) * (size_t)(c->dict_n ? c->dict_n : 1));
        if (!c->dict_at || !c->dict_len) { pq_free(c); return NULL; }
        if (plain_values(p, p + len, c->dict_n, c->dict_at, c->dict_len) < 0) {
            *code = E_PARSE;
            pq_free(c);
            return NULL;
        }
    }
    if (non_direct_rows > 0) {
        c->value_at = malloc(sizeof(uint8_t *) * (size_t)non_direct_rows);
        c->value_len = malloc(sizeof(uint32_t) * (size_t)non_direct_rows);
        if (!c->value_at || !c->value_len) { pq_free(c); return NULL; }
    }
    c->error = 0;
    if (scan_work < 262144) {
        for (int64_t i = 0; i < c->n_pages; i++) {
            page *pg = &c->pages[i];
            if (pg->type == PAGE_DICTIONARY) continue;
            int rc = pq_scan_one_page(c, pg);
            if (rc) { *code = rc; pq_free(c); return NULL; }
        }
    } else {
        if (pq_run_scan_workers(c, threads)) { pq_free(c); return NULL; }
        if (c->error) { *code = c->error; pq_free(c); return NULL; }
    }
    int64_t value = 0, bytes = 0;
    for (int64_t i = 0; i < c->n_pages; i++) {
        page *pg = &c->pages[i];
        if (pg->type == PAGE_DICTIONARY) continue;
        value += pg->num_values - pg->num_nulls;
        bytes += pg->value_bytes;
    }
    c->n_values = value;
    c->n_bytes = bytes;
    totals[0] = rows;
    totals[1] = rows - value;
    totals[2] = bytes;
    *code = 0;
    return c;
}

#endif /* PQ_UNIT_HOLDS(2) */

/* ==========================================================================
 * UNIT 1: Thread pool, scan_worker, fill_worker, pq_fill (only pthread.h unit)
 * ========================================================================== */
#if PQ_UNIT_HOLDS(1)

static void *scan_worker(void *arg) {
    column *c = arg;
    for (;;) {
        int64_t i = __atomic_fetch_add(&c->next, 1, __ATOMIC_RELAXED);
        if (i >= c->n_pages || __atomic_load_n(&c->error, __ATOMIC_RELAXED)) return NULL;
        page *pg = &c->pages[i];
        if (pg->type == PAGE_DICTIONARY) continue;
        int rc = pq_scan_one_page(c, pg);
        if (rc) __atomic_store_n(&c->error, rc, __ATOMIC_RELAXED);
    }
}

typedef struct {
    column *c;
    uint8_t *win;
} fill_task;

static void *fill_worker(void *arg) {
    fill_task *task = arg;
    column *c = task->c;
    uint8_t *win = task->win;
    for (;;) {
        int64_t i = __atomic_fetch_add(&c->next, 1, __ATOMIC_RELAXED);
        if (i >= c->n_pages || __atomic_load_n(&c->error, __ATOMIC_RELAXED)) break;
        page *pg = &c->pages[i];
        if (pg->type == PAGE_DICTIONARY) continue;
        if (pg->direct_plain) {
            int rc = pq_fill_direct_plain(c, pg, win);
            if (rc) {
                __atomic_store_n(&c->error, rc, __ATOMIC_RELAXED);
                break;
            }
            continue;
        }
        int64_t value = pg->first_value, byte = pg->first_byte;
        for (int64_t row = pg->first_row; row < pg->first_row + pg->num_values; row++) {
            if (c->present[row]) {
                uint32_t length = c->value_len[value];
                PQ_MEMCPY(c->data + byte, c->value_at[value], length);
                byte += length;
                value++;
            }
            if (c->offsets64) c->offsets64[row + 1] = byte; else c->offsets32[row + 1] = (int32_t)byte;
        }
    }
    return NULL;
}

static int run_workers(column *c, int threads, void *(*work)(void *)) {
    if (threads < 1) threads = 1;
    if (threads > c->n_pages) threads = (int)(c->n_pages ? c->n_pages : 1);
    pthread_t *ids = malloc(sizeof(pthread_t) * (size_t)threads);
    if (!ids) return E_MEMORY;
    __atomic_store_n(&c->next, 0, __ATOMIC_RELAXED);
    int started = 0;
    for (; started < threads - 1; started++)
        if (pthread_create(&ids[started], NULL, work, c)) break;
    work(c);
    for (int i = 0; i < started; i++) pthread_join(ids[i], NULL);
    free(ids);
    return 0;
}

static int run_fill_workers(column *c, int threads) {
    if (threads < 1) threads = 1;
    if (threads > c->n_pages) threads = (int)(c->n_pages ? c->n_pages : 1);
    pthread_t *ids = malloc(sizeof(pthread_t) * (size_t)threads);
    fill_task *tasks = malloc(sizeof(fill_task) * (size_t)threads);
    uint8_t *wins = c->direct_mode ? malloc((size_t)threads * PQ_WIN_CAP) : NULL;
    if (!ids || !tasks || (c->direct_mode && !wins)) {
        free(wins); free(tasks); free(ids);
        return E_MEMORY;
    }
    for (int i = 0; i < threads; i++) {
        tasks[i].c = c;
        tasks[i].win = wins ? wins + (size_t)i * PQ_WIN_CAP : NULL;
    }
    __atomic_store_n(&c->next, 0, __ATOMIC_RELAXED);
    int started = 0;
    for (; started < threads - 1; started++)
        if (pthread_create(&ids[started], NULL, fill_worker, &tasks[started])) break;
    fill_worker(&tasks[started]);
    for (int i = 0; i < started; i++) pthread_join(ids[i], NULL);
    free(wins);
    free(tasks);
    free(ids);
    return 0;
}

PQ_CROSS_UNIT int pq_run_scan_workers(column *c, int threads) {
    return run_workers(c, threads, scan_worker);
}

int32_t pq_fill(column *c, void *offsets, int32_t wide, uint8_t *data, uint8_t *validity, int32_t threads) {
    c->offsets32 = wide ? NULL : offsets;
    c->offsets64 = wide ? offsets : NULL;
    c->data = data;
    int64_t byte = 0;
    for (int64_t i = 0; i < c->n_pages; i++) {
        page *pg = &c->pages[i];
        if (pg->type == PAGE_DICTIONARY) continue;
        pg->first_byte = byte;
        byte += pg->value_bytes;
    }
    if (wide) c->offsets64[0] = 0; else c->offsets32[0] = 0;
    __atomic_store_n(&c->error, 0, __ATOMIC_RELAXED);
    if (run_fill_workers(c, threads)) return E_MEMORY;
    int32_t err = __atomic_load_n(&c->error, __ATOMIC_RELAXED);
    if (err) return err;
    if (validity)
        for (int64_t row = 0; row < c->n_rows; row++)
            if (c->present[row]) validity[row >> 3] |= (uint8_t)(1u << (row & 7));
    return 0;
}

#endif /* PQ_UNIT_HOLDS(1) */

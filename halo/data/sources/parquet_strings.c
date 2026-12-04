/* One BYTE_ARRAY column chunk of a parquet file decoded into Arrow string buffers on several threads: data pages v1
 * and v2, PLAIN and dictionary (PLAIN_DICTIONARY, RLE_DICTIONARY) values, SNAPPY or no compression, a flat column with
 * a definition level of at most 1. pq_scan reads the page headers, then the workers each take pages: decompress into
 * the page's own slot, read the definition levels and find every value's bytes. pq_fill writes the offsets and copies
 * the values, again page by page; the validity bitmap is written after them on the calling thread. Any other shape, or
 * bytes that do not parse, make pq_scan return a negative code and the caller reads the column another way. */
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { PAGE_DATA = 0, PAGE_DICTIONARY = 2, PAGE_DATA_V2 = 3 };
enum { ENC_PLAIN = 0, ENC_PLAIN_DICTIONARY = 2, ENC_RLE = 3, ENC_RLE_DICTIONARY = 8 };
enum { CODEC_UNCOMPRESSED = 0, CODEC_SNAPPY = 1 };
enum { E_SHAPE = -1, E_PARSE = -2, E_MEMORY = -3 };

typedef struct {
    int32_t type, encoding, def_encoding, v2_compressed;
    int64_t num_values, num_nulls, payload, compressed, uncompressed, def_bytes, rep_bytes;
    int64_t slot;                       /* where the page's decompressed bytes start in the scratch buffer */
    int64_t first_row, first_value;     /* the page's first row and first non-null value in the chunk */
    int64_t value_bytes, first_byte;    /* the bytes of the page's values, and the bytes before them */
} page;

typedef struct {
    const uint8_t *chunk;
    int64_t chunk_len, codec, max_def;
    page *pages;
    int64_t n_pages, n_rows, n_values, n_bytes, dict_page;
    uint8_t *scratch;
    const uint8_t **value_at;           /* per non-null value: its bytes */
    uint32_t *value_len;
    uint8_t *present;                   /* per row: 1 when the value is not null */
    const uint8_t **dict_at;
    uint32_t *dict_len;
    int64_t dict_n;
    atomic_llong next;
    atomic_int error;
    int32_t *offsets32;
    int64_t *offsets64;
    uint8_t *data;
} column;

/* ---- Thrift compact protocol: just enough for PageHeader ---- */
typedef struct { const uint8_t *p, *end; int bad; } reader;

static uint64_t read_varint(reader *r) {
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
    case 1: case 2: return;                                        /* bool, value in the type */
    case 3: if (r->p >= r->end) r->bad = 1; else r->p++; return;   /* byte */
    case 4: case 5: case 6: read_varint(r); return;                /* i16, i32, i64 */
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

/* Reads the fields of a struct: ids 1..15 of type i32/i64 into values[id], bools into values[id] as 1/0; nested
 * structs are skipped unless want_struct names their id, which is then read the same way into nested. */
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

/* ---- Snappy ---- */
static int snappy_decompress(const uint8_t *in, int64_t in_len, uint8_t *out, int64_t out_len) {
    reader r = {in, in + in_len, 0};
    uint64_t total = read_varint(&r);
    if (r.bad || (int64_t)total != out_len) return E_PARSE;
    const uint8_t *p = r.p, *end = in + in_len;
    int64_t o = 0;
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
            memcpy(out + o, p, (size_t)length);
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
            offset = p[0] | (p[1] << 8);
            p += 2;
            break;
        default:
            if (end - p < 4) return E_PARSE;
            length = (tag >> 2) + 1;
            offset = (int64_t)p[0] | ((int64_t)p[1] << 8) | ((int64_t)p[2] << 16) | ((int64_t)p[3] << 24);
            p += 4;
        }
        if (offset <= 0 || offset > o || out_len - o < length) return E_PARSE;
        uint8_t *dst = out + o;
        const uint8_t *src = dst - offset;
        if (offset >= length) memcpy(dst, src, (size_t)length);
        else for (int64_t i = 0; i < length; i++) dst[i] = src[i];
        o += length;
    }
    return o == out_len ? 0 : E_PARSE;
}

/* ---- RLE / bit-packed hybrid ---- */
/* Decodes count values of bit_width (0..32) into out; returns 0, or E_PARSE. */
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

/* ---- decoding ---- */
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
        memcpy(c->scratch + pg->slot, c->chunk + pg->payload, (size_t)levels);
        return snappy_decompress(c->chunk + pg->payload + levels, pg->compressed - levels, c->scratch + pg->slot + levels,
                                 pg->uncompressed - levels);
    }
    return snappy_decompress(c->chunk + pg->payload, pg->compressed, c->scratch + pg->slot, pg->uncompressed);
}

/* PLAIN byte arrays: n of them from p, into at/len; returns the bytes they hold, or E_PARSE. */
static int64_t plain_values(const uint8_t *p, const uint8_t *end, int64_t n, const uint8_t **at, uint32_t *len) {
    int64_t total = 0;
    for (int64_t i = 0; i < n; i++) {
        if (end - p < 4) return E_PARSE;
        uint32_t length = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        p += 4;
        if ((uint64_t)(end - p) < length) return E_PARSE;
        at[i] = p;
        len[i] = length;
        p += length;
        total += length;
    }
    return total;
}

/* A data page after its decompression: definition levels into present, values into value_at/value_len. */
static int decode_data_page(column *c, page *pg) {
    int64_t len;
    const uint8_t *p = page_bytes(c, pg, &len), *end = p + len;
    int64_t rows = pg->num_values, nulls = 0;
    uint8_t *present = c->present + pg->first_row;
    if (pg->type == PAGE_DATA_V2 && (pg->rep_bytes != 0 || pg->def_bytes + pg->rep_bytes > len)) return E_PARSE;
    if (c->max_def == 0) {
        memset(present, 1, (size_t)rows);
        if (pg->type == PAGE_DATA_V2) p += pg->def_bytes;
    } else {
        const uint8_t *levels_end;
        if (pg->type == PAGE_DATA_V2) {
            if (pg->def_bytes > len) return E_PARSE;
            levels_end = p + pg->def_bytes;
        } else {
            if (pg->def_encoding != ENC_RLE || end - p < 4) return E_PARSE;
            uint32_t n = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            p += 4;
            if ((uint64_t)(end - p) < n) return E_PARSE;
            levels_end = p + n;
        }
        uint32_t *levels = malloc((size_t)(rows ? rows : 1) * sizeof(uint32_t));
        if (!levels) return E_MEMORY;
        int bad = rle_hybrid(p, levels_end, 1, rows, levels);
        for (int64_t i = 0; i < rows && !bad; i++) {
            if (levels[i] > 1) bad = E_PARSE;
            present[i] = (uint8_t)levels[i];
            nulls += !levels[i];
        }
        free(levels);
        if (bad) return bad;
        p = levels_end;
    }
    int64_t n = rows - nulls;
    if (pg->type == PAGE_DATA_V2 && pg->num_nulls != nulls) return E_PARSE;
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

static void *scan_worker(void *arg) {
    column *c = arg;
    for (;;) {
        int64_t i = atomic_fetch_add(&c->next, 1);
        if (i >= c->n_pages || atomic_load(&c->error)) return NULL;
        page *pg = &c->pages[i];
        if (pg->type == PAGE_DICTIONARY) continue;
        int rc = decompress_page(c, pg);
        if (!rc) rc = decode_data_page(c, pg);
        if (rc) atomic_store(&c->error, rc);
    }
}

static void *fill_worker(void *arg) {
    column *c = arg;
    for (;;) {
        int64_t i = atomic_fetch_add(&c->next, 1);
        if (i >= c->n_pages) return NULL;
        page *pg = &c->pages[i];
        if (pg->type == PAGE_DICTIONARY) continue;
        int64_t value = pg->first_value, byte = pg->first_byte;
        for (int64_t row = pg->first_row; row < pg->first_row + pg->num_values; row++) {
            if (c->present[row]) {
                uint32_t length = c->value_len[value];
                memcpy(c->data + byte, c->value_at[value], length);
                byte += length;
                value++;
            }
            if (c->offsets64) c->offsets64[row + 1] = byte; else c->offsets32[row + 1] = (int32_t)byte;
        }
    }
}

static int run_workers(column *c, int threads, void *(*work)(void *)) {
    if (threads < 1) threads = 1;
    if (threads > c->n_pages) threads = (int)(c->n_pages ? c->n_pages : 1);
    pthread_t *ids = malloc(sizeof(pthread_t) * (size_t)threads);
    if (!ids) return E_MEMORY;
    atomic_store(&c->next, 0);
    int started = 0;
    for (; started < threads - 1; started++)
        if (pthread_create(&ids[started], NULL, work, c)) break;
    work(c);
    for (int i = 0; i < started; i++) pthread_join(ids[i], NULL);
    free(ids);
    return 0;
}

void pq_free(column *c) {
    if (!c) return;
    free(c->pages); free(c->scratch); free(c->value_at); free(c->value_len); free(c->present);
    free(c->dict_at); free(c->dict_len);
    free(c);
}

/* Scans the column chunk (chunk_len bytes from its first page) of n_rows rows on up to threads threads. totals gets
 * rows, null count and value bytes. Returns the handle, or NULL with *code set. */
column *pq_scan(const uint8_t *chunk, int64_t chunk_len, int64_t n_rows, int32_t codec, int32_t max_def,
                int32_t threads, int64_t *totals, int32_t *code) {
    *code = E_MEMORY;
    if ((codec != CODEC_UNCOMPRESSED && codec != CODEC_SNAPPY) || max_def < 0 || max_def > 1) { *code = E_SHAPE; return NULL; }
    column *c = calloc(1, sizeof(column));
    if (!c) return NULL;
    c->chunk = chunk; c->chunk_len = chunk_len; c->codec = codec; c->max_def = max_def; c->dict_page = -1;
    int64_t capacity = 64, scratch = 0, rows = 0;
    c->pages = malloc(sizeof(page) * (size_t)capacity);
    if (!c->pages) { pq_free(c); return NULL; }
    reader r = {chunk, chunk + chunk_len, 0};
    while (rows < n_rows) {
        int64_t header[16] = {0}, data[16] = {0}, dict[16] = {0}, v2[16] = {0};
        /* the data, dictionary and v2 page headers are fields 5, 7 and 8; one read per kind of struct */
        int16_t last = 0;
        memset(header, 0, sizeof header);
        v2[7] = 1;  /* is_compressed defaults to true */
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
        memset(pg, 0, sizeof *pg);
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
            if (v2[3] != v2[1]) { *code = E_SHAPE; pq_free(c); return NULL; }  /* rows == values: a flat column */
        } else {
            r.p += compressed;  /* an index page holds no values */
            continue;
        }
        if (pg->num_values < 0) { *code = E_PARSE; pq_free(c); return NULL; }
        int stored = !(c->codec == CODEC_UNCOMPRESSED || (pg->type == PAGE_DATA_V2 && !pg->v2_compressed));
        pg->slot = scratch;
        if (stored) scratch += uncompressed;
        if (pg->type != PAGE_DICTIONARY) { pg->first_row = rows; rows += pg->num_values; }
        c->n_pages++;
        r.p += compressed;
    }
    if (rows != n_rows) { *code = E_PARSE; pq_free(c); return NULL; }
    c->n_rows = rows;
    c->scratch = malloc((size_t)(scratch ? scratch : 1));
    c->present = malloc((size_t)(rows ? rows : 1));
    if (!c->scratch || !c->present) { pq_free(c); return NULL; }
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
        if (plain_values(p, p + len, c->dict_n, c->dict_at, c->dict_len) < 0) { *code = E_PARSE; pq_free(c); return NULL; }
    }
    /* The values' places need each page's non-null count, known only from its levels: give every page room for all
     * its rows, then close the gaps after the scan. */
    c->value_at = malloc(sizeof(uint8_t *) * (size_t)(rows ? rows : 1));
    c->value_len = malloc(sizeof(uint32_t) * (size_t)(rows ? rows : 1));
    if (!c->value_at || !c->value_len) { pq_free(c); return NULL; }
    for (int64_t i = 0; i < c->n_pages; i++) c->pages[i].first_value = c->pages[i].first_row;
    atomic_store(&c->error, 0);
    if (run_workers(c, threads, scan_worker)) { pq_free(c); return NULL; }
    int error = atomic_load(&c->error);
    if (error) { *code = error; pq_free(c); return NULL; }
    int64_t value = 0, bytes = 0;
    for (int64_t i = 0; i < c->n_pages; i++) {
        page *pg = &c->pages[i];
        if (pg->type == PAGE_DICTIONARY) continue;
        int64_t n = 0;
        for (int64_t row = pg->first_row; row < pg->first_row + pg->num_values; row++) n += c->present[row];
        if (value != pg->first_value) {
            memmove(c->value_at + value, c->value_at + pg->first_value, sizeof(uint8_t *) * (size_t)n);
            memmove(c->value_len + value, c->value_len + pg->first_value, sizeof(uint32_t) * (size_t)n);
        }
        pg->first_value = value;
        value += n;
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

/* Writes the n_rows + 1 offsets (int32 when wide is 0, else int64), the values' bytes, and, when validity is not NULL,
 * the validity bitmap (zeroed by the caller). Returns 0. */
int32_t pq_fill(column *c, void *offsets, int32_t wide, uint8_t *data, uint8_t *validity, int32_t threads) {
    c->offsets32 = wide ? NULL : offsets;
    c->offsets64 = wide ? offsets : NULL;
    c->data = data;
    /* each page's first offset, from the bytes before it, so the pages fill apart */
    int64_t byte = 0;
    for (int64_t i = 0; i < c->n_pages; i++) {
        page *pg = &c->pages[i];
        if (pg->type == PAGE_DICTIONARY) continue;
        pg->first_byte = byte;
        byte += pg->value_bytes;
    }
    if (wide) c->offsets64[0] = 0; else c->offsets32[0] = 0;
    if (run_workers(c, threads, fill_worker)) return E_MEMORY;
    if (validity)
        for (int64_t row = 0; row < c->n_rows; row++)
            if (c->present[row]) validity[row >> 3] |= (uint8_t)(1u << (row & 7));
    return 0;
}

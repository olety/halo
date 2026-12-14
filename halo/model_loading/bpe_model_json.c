/* bpe_model_json.c: strict JSON reader for a BPE tokenizer's "vocab" and "merges".
 * Single-pass top-level scan descends into "model", decodes vocab & merges on 2 threads, maps merges across n_threads. */
#define _POSIX_C_SOURCE 200809L
#ifndef BMJ_UNITS
#define BMJ_UNITS 0
#endif
#define BMJ_UNIT_HOLDS(u) (BMJ_UNITS == 0 || ((BMJ_UNITS >> (u)) & 1))
#if defined(__GNUC__) && !defined(BMJ_USE_STD_HEADERS) && !BMJ_UNIT_HOLDS(1) && !BMJ_UNIT_HOLDS(2)
typedef __SIZE_TYPE__ size_t;
typedef __UINT8_TYPE__ uint8_t;
typedef __INT32_TYPE__ int32_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __INT64_TYPE__ int64_t;
typedef __UINT64_TYPE__ uint64_t;
#define INT64_MAX __INT64_MAX__
#define UINT64_MAX __UINT64_MAX__
#ifndef NULL
#define NULL ((void *)0)
#endif
void *malloc(size_t) __attribute__((__nothrow__, __leaf__, __malloc__));
void *calloc(size_t, size_t) __attribute__((__nothrow__, __leaf__, __malloc__));
void *realloc(void *, size_t) __attribute__((__nothrow__, __leaf__));
void free(void *) __attribute__((__nothrow__, __leaf__));
#define memcpy __builtin_memcpy
#define memmove __builtin_memmove
#define memset __builtin_memset
#define memcmp __builtin_memcmp
#define strlen __builtin_strlen
#define memchr __builtin_memchr
#else
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if BMJ_UNIT_HOLDS(1) || BMJ_UNIT_HOLDS(2)
#include <pthread.h>
#endif
#endif
#if BMJ_UNITS == 0
#define BMJ_CROSS_UNIT static
#else
#define BMJ_CROSS_UNIT __attribute__((visibility("hidden")))
#endif

enum { BMJ_OK = 0, BMJ_NOT_FOUND = 1, BMJ_UNSUPPORTED = 2, BMJ_NOMEM = -1 };
typedef struct {
    int64_t vocab_start, vocab_end, merges_start, merges_end, n_entries;
    uint8_t *names; int64_t *name_offsets; uint32_t *code_points; int64_t *code_point_offsets, *ids;
    int64_t n_merges, *merges, first_missing_merge, *slots, n_slots;
} bpe_model_json_t;
typedef struct { uint8_t *names; int64_t *bounds, count; } merge_text_t;
void bpe_model_json_free(bpe_model_json_t *m);
BMJ_CROSS_UNIT int64_t decode_string(const uint8_t *, int64_t, int64_t, uint8_t *, int64_t *, uint32_t *, int64_t *);
BMJ_CROSS_UNIT int32_t parse_merges(const uint8_t *, int64_t, int64_t, merge_text_t *);
BMJ_CROSS_UNIT int32_t map_merge_text(merge_text_t *, int32_t, bpe_model_json_t *);
BMJ_CROSS_UNIT int32_t read_vocab(const uint8_t *, int64_t, int64_t, bpe_model_json_t *);

#if BMJ_UNIT_HOLDS(1) || BMJ_UNIT_HOLDS(2) || BMJ_UNIT_HOLDS(3)
static inline int is_ws(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
static inline int64_t skip_ws(const uint8_t *s, int64_t n, int64_t i) { while (i < n && is_ws(s[i])) i++; return i; }
static inline int64_t next_item(const uint8_t *s, int64_t n, int64_t i, uint8_t close_ch, int *done) {
    i = skip_ws(s, n, i);
    if (i < n && s[i] == ',') { *done = 0; return skip_ws(s, n, i + 1); }
    if (i < n && s[i] == close_ch) { *done = 1; return i + 1; }
    return -1;
}
static inline uint64_t hash_bytes(const uint8_t *p, int64_t len) {
    uint64_t h = 1469598103934665603ULL;
    for (int64_t k = 0; k < len; k++) h = (h ^ p[k]) * 1099511628211ULL;
    return h ^ (h >> 29);
}
#endif
#if BMJ_UNIT_HOLDS(1) || BMJ_UNIT_HOLDS(2)
static int64_t index_find(const bpe_model_json_t *m, const uint8_t *name, int64_t len) {
    uint64_t mask = (uint64_t)m->n_slots - 1;
    for (uint64_t at = hash_bytes(name, len) & mask;; at = (at + 1) & mask) {
        int64_t slot = m->slots[at]; if (!slot) return -1;
        int64_t e = slot - 1, a = m->name_offsets[e], b = m->name_offsets[e + 1];
        if (b - a == len && memcmp(m->names + a, name, (size_t)len) == 0) return e;
    }
}
#endif

#if BMJ_UNIT_HOLDS(4)
static int hex4(const uint8_t *p, uint32_t *u) {
    uint32_t v = 0;
    for (int k = 0; k < 4; k++) {
        uint8_t c = p[k]; v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if ((c | 0x20u) >= 'a' && (c | 0x20u) <= 'f') v |= (uint32_t)((c | 0x20u) - 'a' + 10);
        else return 0;
    }
    *u = v; return 1;
}
static int64_t put_utf8(uint8_t *out, uint32_t cp) {
    if (cp < 0x80) { out[0] = (uint8_t)cp; return 1; }
    if (cp < 0x800) { out[0] = (uint8_t)(0xC0 | (cp >> 6)); out[1] = (uint8_t)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) { out[0] = (uint8_t)(0xE0 | (cp >> 12)); out[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F)); out[2] = (uint8_t)(0x80 | (cp & 0x3F)); return 3; }
    out[0] = (uint8_t)(0xF0 | (cp >> 18)); out[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F)); out[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F)); out[3] = (uint8_t)(0x80 | (cp & 0x3F)); return 4;
}
static int utf8_one(const uint8_t *p, int64_t left, uint32_t *cp) {
    uint8_t c = p[0]; if (c < 0x80) { *cp = c; return 1; }
    int len; uint32_t v, min;
    if ((c & 0xE0) == 0xC0) { len = 2; v = c & 0x1F; min = 0x80; }
    else if ((c & 0xF0) == 0xE0) { len = 3; v = c & 0x0F; min = 0x800; }
    else if ((c & 0xF8) == 0xF0) { len = 4; v = c & 0x07; min = 0x10000; }
    else return 0;
    if (left < len) return 0;
    for (int k = 1; k < len; k++) { if ((p[k] & 0xC0) != 0x80) return 0; v = (v << 6) | (p[k] & 0x3F); }
    if (v < min || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) return 0;
    *cp = v; return len;
}
BMJ_CROSS_UNIT int64_t decode_string(const uint8_t *s, int64_t n, int64_t i, uint8_t *out, int64_t *out_len, uint32_t *cps, int64_t *n_cps) {
    int64_t o = 0, c = 0; if (i >= n || s[i] != '"') return -1;
    for (i++; i < n;) {
        uint8_t ch = s[i]; uint32_t cp;
        if (ch == '"') { if (out_len) *out_len = o; if (n_cps) *n_cps = c; return i + 1; }
        if (ch < 0x20) return -1;
        if (ch == '\\') {
            if (i + 1 >= n) return -1;
            uint8_t e = s[i + 1]; i += 2;
            switch (e) {
            case '"': cp = '"'; break; case '\\': cp = '\\'; break; case '/': cp = '/'; break;
            case 'b': cp = '\b'; break; case 'f': cp = '\f'; break; case 'n': cp = '\n'; break; case 'r': cp = '\r'; break; case 't': cp = '\t'; break;
            case 'u': {
                uint32_t low; if (i + 4 > n || !hex4(s + i, &cp)) return -1;
                i += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= n && s[i] == '\\' && s[i + 1] == 'u' && hex4(s + i + 2, &low) && low >= 0xDC00 && low <= 0xDFFF) { cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00); i += 6; }
                break;
            }
            default: return -1;
            }
        } else { int len = utf8_one(s + i, n - i, &cp); if (!len) return -1; i += len; }
        o += out ? put_utf8(out + o, cp) : (cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4);
        if (cps) cps[c] = cp;
        c++;
    }
    return -1;
}
#endif

#if BMJ_UNIT_HOLDS(3)
static int64_t read_integer(const uint8_t *s, int64_t n, int64_t i, int64_t *value) {
    int neg = i < n && s[i] == '-'; if (neg) i++;
    if (i >= n || s[i] < '0' || s[i] > '9' || (s[i] == '0' && i + 1 < n && s[i + 1] >= '0' && s[i + 1] <= '9')) return -1;
    uint64_t v = 0;
    for (; i < n && s[i] >= '0' && s[i] <= '9'; i++) { if (v > (UINT64_MAX - 9) / 10) return -1; v = v * 10 + (uint64_t)(s[i] - '0'); }
    if ((i < n && (s[i] == '.' || s[i] == 'e' || s[i] == 'E')) || v > (uint64_t)INT64_MAX + (neg ? 1u : 0u)) return -1;
    *value = neg ? (int64_t)(0 - v) : (int64_t)v; return i;
}
static int index_insert(bpe_model_json_t *m, int64_t e) {
    const uint8_t *name = m->names + m->name_offsets[e]; int64_t len = m->name_offsets[e + 1] - m->name_offsets[e];
    uint64_t mask = (uint64_t)m->n_slots - 1;
    for (uint64_t at = hash_bytes(name, len) & mask;; at = (at + 1) & mask) {
        int64_t slot = m->slots[at]; if (!slot) { m->slots[at] = e + 1; return 1; }
        int64_t o = slot - 1, a = m->name_offsets[o], b = m->name_offsets[o + 1];
        if (b - a == len && memcmp(m->names + a, name, (size_t)len) == 0) return 0;
    }
}
BMJ_CROSS_UNIT int32_t read_vocab(const uint8_t *s, int64_t start, int64_t end, bpe_model_json_t *m) {
    int64_t span = end - start, cap = span / 4 + 2;
    m->names = malloc((size_t)span + 1); m->code_points = malloc(4u * ((size_t)span + 1));
    m->name_offsets = malloc(8u * (size_t)cap); m->code_point_offsets = malloc(8u * (size_t)cap); m->ids = malloc(8u * (size_t)cap);
    if (!m->names || !m->code_points || !m->name_offsets || !m->code_point_offsets || !m->ids) return BMJ_NOMEM;
    int64_t i = skip_ws(s, end, start), e = 0, o = 0, c = 0; m->name_offsets[0] = m->code_point_offsets[0] = 0;
    if (i >= end || s[i] != '{') return BMJ_UNSUPPORTED;
    i = skip_ws(s, end, i + 1);
    if (i < end && s[i] == '}') i++;
    else for (;;) {
        int64_t len, cps; int done;
        if (e + 1 >= cap || (i = decode_string(s, end, i, m->names + o, &len, m->code_points + c, &cps)) < 0) return BMJ_UNSUPPORTED;
        i = skip_ws(s, end, i); if (i >= end || s[i] != ':') return BMJ_UNSUPPORTED;
        if ((i = read_integer(s, end, skip_ws(s, end, i + 1), &m->ids[e])) < 0) return BMJ_UNSUPPORTED;
        o += len; c += cps; e++; m->name_offsets[e] = o; m->code_point_offsets[e] = c;
        if ((i = next_item(s, end, i, '}', &done)) < 0) return BMJ_UNSUPPORTED;
        if (done) break;
    }
    if (skip_ws(s, end, i) != end) return BMJ_UNSUPPORTED;
    m->n_entries = e;
    uint8_t *rn = realloc(m->names, (size_t)o + 1); if (rn) m->names = rn;
    uint32_t *rc = realloc(m->code_points, 4u * ((size_t)c + 1)); if (rc) m->code_points = rc;
    for (m->n_slots = 16; m->n_slots < 2 * e; m->n_slots *= 2) {}
    if (!(m->slots = calloc((size_t)m->n_slots, 8u))) return BMJ_NOMEM;
    for (int64_t k = 0; k < e; k++) if (!index_insert(m, k)) return BMJ_UNSUPPORTED;
    return BMJ_OK;
}
#endif

#if BMJ_UNIT_HOLDS(1)
typedef struct { const bpe_model_json_t *m; const uint8_t *names; const int64_t *bounds; int64_t first, last, missing; } merge_task_t;
static void *map_merges(void *arg) {
    merge_task_t *t = arg; const bpe_model_json_t *m = t->m; t->missing = -1;
    for (int64_t k = t->first; k < t->last; k++) {
        const int64_t *b = t->bounds + 3 * k;
        int64_t l = index_find(m, t->names + b[0], b[1] - b[0]), r = index_find(m, t->names + b[1], b[2] - b[1]), mg = index_find(m, t->names + b[0], b[2] - b[0]);
        if (l < 0 || r < 0 || mg < 0) { t->missing = k; break; }
        m->merges[k] = m->ids[l]; m->merges[m->n_merges + k] = m->ids[r]; m->merges[2 * m->n_merges + k] = m->ids[mg];
    }
    return NULL;
}
BMJ_CROSS_UNIT int32_t parse_merges(const uint8_t *s, int64_t start, int64_t end, merge_text_t *text) {
    int64_t span = end - start, cap = span / 4 + 2, i = skip_ws(s, end, start), k = 0, o = 0;
    uint8_t *names = malloc((size_t)span + 1); int64_t *bounds = malloc(24u * (size_t)cap); int32_t status = BMJ_UNSUPPORTED;
    if (!names || !bounds) { status = BMJ_NOMEM; goto done; }
    if (i >= end || s[i] != '[') goto done;
    i = skip_ws(s, end, i + 1);
    if (i < end && s[i] == ']') i++;
    else for (;;) {
        int64_t len; int done_arr; if (k + 1 >= cap) goto done;
        int64_t *b = bounds + 3 * k; b[0] = o;
        if (i < end && s[i] == '[') {
            if ((i = decode_string(s, end, skip_ws(s, end, i + 1), names + o, &len, NULL, NULL)) < 0) goto done;
            o += len; b[1] = o; i = skip_ws(s, end, i); if (i >= end || s[i] != ',') goto done;
            if ((i = decode_string(s, end, skip_ws(s, end, i + 1), names + o, &len, NULL, NULL)) < 0) goto done;
            o += len; i = skip_ws(s, end, i); if (i >= end || s[i] != ']') goto done; i++;
        } else {
            if ((i = decode_string(s, end, i, names + o, &len, NULL, NULL)) < 0) goto done;
            uint8_t *sp = memchr(names + o, ' ', (size_t)len); if (!sp) goto done;
            int64_t al = sp - (names + o); memmove(sp, sp + 1, (size_t)(len - al - 1)); b[1] = o + al; o += len - 1;
        }
        b[2] = o; k++;
        if ((i = next_item(s, end, i, ']', &done_arr)) < 0) goto done;
        if (done_arr) break;
    }
    if (skip_ws(s, end, i) != end) goto done;
    *text = (merge_text_t){names, bounds, k}; return BMJ_OK;
done:
    free(names); free(bounds); *text = (merge_text_t){NULL, NULL, 0}; return status;
}
BMJ_CROSS_UNIT int32_t map_merge_text(merge_text_t *text, int32_t nt, bpe_model_json_t *m) {
    uint8_t *names = text->names; int64_t *bounds = text->bounds, k = text->count; int32_t status = BMJ_NOMEM; m->n_merges = k;
    if (!(m->merges = malloc(24u * (size_t)(k ? k : 1)))) goto done;
    nt = nt < 1 ? 1 : (nt > 64 ? 64 : nt); if ((int64_t)nt > k / 4096 + 1) nt = (int32_t)(k / 4096 + 1);
    merge_task_t tasks[64]; pthread_t ths[64]; int started[64] = {0};
    for (int32_t t = 0; t < nt; t++) { tasks[t] = (merge_task_t){m, names, bounds, k * t / nt, k * (t + 1) / nt, -1}; started[t] = t > 0 && pthread_create(&ths[t], NULL, map_merges, &tasks[t]) == 0; }
    for (int32_t t = 0; t < nt; t++) if (!started[t]) map_merges(&tasks[t]);
    m->first_missing_merge = -1; status = BMJ_OK;
    for (int32_t t = 0; t < nt; t++) { if (started[t]) pthread_join(ths[t], NULL); if (m->first_missing_merge < 0 && tasks[t].missing >= 0) m->first_missing_merge = tasks[t].missing; }
done:
    free(names); free(bounds); *text = (merge_text_t){NULL, NULL, 0}; return status;
}
#endif

#if BMJ_UNIT_HOLDS(2)
static int64_t string_end(const uint8_t *s, int64_t n, int64_t i) {
    if (i >= n || s[i] != '"') return -1;
    for (i++; i < n; i++) { if (s[i] == '\\') i++; else if (s[i] == '"') return i + 1; }
    return -1;
}
static int64_t value_end(const uint8_t *s, int64_t n, int64_t i) {
    i = skip_ws(s, n, i); if (i >= n) return -1;
    if (s[i] == '"') return string_end(s, n, i);
    if (s[i] == '{' || s[i] == '[') {
        for (int64_t depth = 0; i < n; i++) {
            uint8_t c = s[i];
            if (c == '"') { if ((i = string_end(s, n, i)) < 0) return -1; i--; }
            else if (c == '{' || c == '[') depth++;
            else if (c == '}' || c == ']') { if (--depth == 0) return i + 1; }
        }
        return -1;
    }
    int64_t start = i; while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']' && !is_ws(s[i])) i++;
    return i > start ? i : -1;
}
static int is_key(const uint8_t *s, int64_t n, int64_t i, const char *key, int64_t *end) {
    *end = string_end(s, n, i); size_t len = strlen(key);
    return *end >= 0 && (size_t)(*end - i - 2) == len && memcmp(s + i + 1, key, len) == 0;
}
static int64_t object_spans(const uint8_t *s, int64_t n, int64_t i, const char *ka, int64_t sa[2], const char *kb, int64_t sb[2]) {
    sa[0] = sa[1] = sb[0] = sb[1] = -1; if (i >= n || s[i] != '{') return -1;
    i = skip_ws(s, n, i + 1); if (i < n && s[i] == '}') return i + 1;
    for (;;) {
        int64_t ke; int a = is_key(s, n, i, ka, &ke), b = !a && kb && is_key(s, n, i, kb, &ke), done;
        if (ke < 0 || (i = skip_ws(s, n, ke)) >= n || s[i] != ':') return -1;
        int64_t st = skip_ws(s, n, i + 1), en = value_end(s, n, st); if (en < 0) return -1;
        if (a || b) { int64_t *sp = a ? sa : sb; if (sp[0] >= 0) return -2; sp[0] = st; sp[1] = en; }
        if ((i = next_item(s, n, en, '}', &done)) < 0) return -1;
        if (done) return i;
    }
}
typedef struct { const uint8_t *s; int64_t start, end; bpe_model_json_t *m; int32_t status; } vocab_read_t;
static void *read_vocab_on_thread(void *arg) { vocab_read_t *t = arg; t->status = read_vocab(t->s, t->start, t->end, t->m); return NULL; }
int32_t bpe_model_json_read(const uint8_t *json, int64_t n, int32_t n_threads, bpe_model_json_t *out) {
    memset(out, 0, sizeof(*out)); out->vocab_start = out->vocab_end = out->merges_start = out->merges_end = out->first_missing_merge = -1;
    int64_t i = skip_ws(json, n, 0), vocab[2] = {-1, -1}, merges[2] = {-1, -1}; int saw_m = 0, m_obj = 0;
    if (i >= n || json[i] != '{') return BMJ_UNSUPPORTED;
    i = skip_ws(json, n, i + 1);
    if (i < n && json[i] == '}') i++;
    else for (;;) {
        int64_t ke, en; int is_m = is_key(json, n, i, "model", &ke), done;
        if (ke < 0 || (i = skip_ws(json, n, ke)) >= n || json[i] != ':') return BMJ_UNSUPPORTED;
        int64_t st = skip_ws(json, n, i + 1);
        if (is_m) {
            if (saw_m) return BMJ_UNSUPPORTED;
            saw_m = 1; en = (st < n && json[st] == '{') ? (m_obj = 1, object_spans(json, n, st, "vocab", vocab, "merges", merges)) : value_end(json, n, st);
        } else en = value_end(json, n, st);
        if (en < 0 || (i = next_item(json, n, en, '}', &done)) < 0) return BMJ_UNSUPPORTED;
        if (done) break;
    }
    if (skip_ws(json, n, i) != n) return BMJ_UNSUPPORTED;
    if (!saw_m || !m_obj || vocab[0] < 0 || merges[0] < 0) return BMJ_NOT_FOUND;
    out->vocab_start = vocab[0]; out->vocab_end = vocab[1]; out->merges_start = merges[0]; out->merges_end = merges[1];
    vocab_read_t words = {json, vocab[0], vocab[1], out, BMJ_UNSUPPORTED}; pthread_t reader;
    int apart = pthread_create(&reader, NULL, read_vocab_on_thread, &words) == 0;
    merge_text_t text; int32_t ms = parse_merges(json, merges[0], merges[1], &text);
    if (apart) pthread_join(reader, NULL); else read_vocab_on_thread(&words);
    int32_t status = words.status == BMJ_OK ? (ms == BMJ_OK ? map_merge_text(&text, n_threads, out) : ms) : words.status;
    free(text.names); free(text.bounds);
    if (status != BMJ_OK) { bpe_model_json_free(out); out->vocab_start = vocab[0]; out->vocab_end = vocab[1]; out->merges_start = merges[0]; out->merges_end = merges[1]; }
    return status;
}
int32_t bpe_model_json_find(const bpe_model_json_t *m, const uint8_t *name, int64_t len, int64_t *id) {
    if (!m || !m->slots) return 0;
    int64_t e = index_find(m, name, len); if (e < 0) return 0;
    *id = m->ids[e]; return 1;
}
void bpe_model_json_free(bpe_model_json_t *m) {
    if (!m) return;
    free(m->names); free(m->name_offsets); free(m->code_points); free(m->code_point_offsets); free(m->ids); free(m->merges); free(m->slots);
    int64_t miss = m->first_missing_merge; memset(m, 0, sizeof(*m)); m->first_missing_merge = miss;
}
#endif

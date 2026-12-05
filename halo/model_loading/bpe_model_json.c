/* bpe_model_json.c: see bpe_model_json.h. The top level and the model object are scanned for the spans of "vocab"
 * and "merges" (other values skipped, not checked: the caller parses them in Python); the two values are read strictly,
 * as Python's json.loads(strict=True) reads them, and the merges' names looked up in a hash index of the vocabulary.
 * The two scans run on two threads at once, and so do the two reads; the answer is the one they give in sequence. */
#define _POSIX_C_SOURCE 200809L

#include "bpe_model_json.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

/* BMJ_UNITS, a bit mask of the units one compile builds (unset or 0: the whole file): unit 1 reads the merges, unit 2
 * finds the spans and holds the exported functions, unit 3 reads the vocabulary, unit 4 decodes strings. The functions
 * one unit calls in another are static in the whole file and hidden in a unit. */
#ifndef BMJ_UNITS
#define BMJ_UNITS 0
#endif
#define BMJ_UNIT_HOLDS(u) (BMJ_UNITS == 0 || ((BMJ_UNITS >> (u)) & 1))
#if BMJ_UNITS == 0
#define BMJ_CROSS_UNIT static
#else
#define BMJ_CROSS_UNIT __attribute__((visibility("hidden")))
#endif

BMJ_CROSS_UNIT int64_t decode_string(const uint8_t *s, int64_t n, int64_t i, uint8_t *out, int64_t *out_len,
                                     uint32_t *cps, int64_t *n_cps);
/* The merges as read from their JSON array: their names back to back, each left name right before its right name, and
 * per merge the bounds map_merges reads (left start, left end = right start, right end). */
typedef struct {
    uint8_t *names;
    int64_t *bounds;
    int64_t count;
} merge_text_t;

BMJ_CROSS_UNIT int32_t parse_merges(const uint8_t *s, int64_t start, int64_t end, merge_text_t *text);
BMJ_CROSS_UNIT int32_t map_merge_text(merge_text_t *text, int32_t n_threads, bpe_model_json_t *m);
BMJ_CROSS_UNIT int32_t read_vocab(const uint8_t *s, int64_t start, int64_t end, bpe_model_json_t *m);

#if BMJ_UNIT_HOLDS(1) || BMJ_UNIT_HOLDS(2) || BMJ_UNIT_HOLDS(3)
static int64_t skip_ws(const uint8_t *s, int64_t n, int64_t i) {
    while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
    return i;
}
#endif

#if BMJ_UNIT_HOLDS(2)
/* The index after the JSON string starting at s[i] == '"', or -1. */
static int64_t string_end(const uint8_t *s, int64_t n, int64_t i) {
    if (i >= n || s[i] != '"') return -1;
    for (i++; i < n; i++) {
        if (s[i] == '\\') {
            i++;
        } else if (s[i] == '"') {
            return i + 1;
        }
    }
    return -1;
}

/* The index after the JSON value at s[i] (after white space), for skipping, or -1. */
static int64_t value_end(const uint8_t *s, int64_t n, int64_t i) {
    i = skip_ws(s, n, i);
    if (i >= n) return -1;
    if (s[i] == '"') return string_end(s, n, i);
    if (s[i] == '{' || s[i] == '[') {
        int64_t depth = 0;
        for (; i < n; i++) {
            uint8_t c = s[i];
            if (c == '"') {
                int64_t end = string_end(s, n, i);
                if (end < 0) return -1;
                i = end - 1;
            } else if (c == '{' || c == '[') {
                depth++;
            } else if (c == '}' || c == ']') {
                if (--depth == 0) return i + 1;
            }
        }
        return -1;
    }
    int64_t start = i;
    while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\t' && s[i] != '\n' &&
           s[i] != '\r') {
        i++;
    }
    return i > start ? i : -1;
}

/* Whether the raw JSON string at s[i] is exactly "key" (no escapes), and the index after it in *end. */
static int is_key(const uint8_t *s, int64_t n, int64_t i, const char *key, int64_t *end) {
    *end = string_end(s, n, i);
    if (*end < 0) return 0;
    size_t len = strlen(key);
    return (size_t)(*end - i - 2) == len && memcmp(s + i + 1, key, len) == 0;
}

/* Scans the object at s[i] == '{' for the values of key_a and key_b: their spans, -1 where absent. Returns the index
 * after the object, -1 for JSON it cannot scan, -2 where a key appears twice. */
static int64_t object_spans(const uint8_t *s, int64_t n, int64_t i, const char *key_a, int64_t span_a[2],
                            const char *key_b, int64_t span_b[2]) {
    span_a[0] = span_a[1] = span_b[0] = span_b[1] = -1;
    if (i >= n || s[i] != '{') return -1;
    i = skip_ws(s, n, i + 1);
    if (i < n && s[i] == '}') return i + 1;
    for (;;) {
        int64_t key_end;
        int a = is_key(s, n, i, key_a, &key_end);
        int b = !a && key_b && is_key(s, n, i, key_b, &key_end);
        if (key_end < 0) return -1;
        i = skip_ws(s, n, key_end);
        if (i >= n || s[i] != ':') return -1;
        int64_t start = skip_ws(s, n, i + 1);
        int64_t end = value_end(s, n, start);
        if (end < 0) return -1;
        if (a || b) {
            int64_t *span = a ? span_a : span_b;
            if (span[0] >= 0) return -2;
            span[0] = start;
            span[1] = end;
        }
        i = skip_ws(s, n, end);
        if (i < n && s[i] == ',') {
            i = skip_ws(s, n, i + 1);
            continue;
        }
        if (i < n && s[i] == '}') return i + 1;
        return -1;
    }
}

#endif

#if BMJ_UNIT_HOLDS(4)
static int hex4(const uint8_t *p, uint32_t *u) {
    uint32_t v = 0;
    for (int k = 0; k < 4; k++) {
        uint8_t c = p[k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        else return 0;
    }
    *u = v;
    return 1;
}

static int64_t put_utf8(uint8_t *out, uint32_t cp) {
    if (cp < 0x80) {
        out[0] = (uint8_t)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (uint8_t)(0xC0 | (cp >> 6));
        out[1] = (uint8_t)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (uint8_t)(0xE0 | (cp >> 12));
        out[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (uint8_t)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (uint8_t)(0xF0 | (cp >> 18));
    out[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (uint8_t)(0x80 | (cp & 0x3F));
    return 4;
}

/* One UTF-8 sequence at p[0:left]: its code point and length, or 0 where it is not well-formed UTF-8. */
static int utf8_one(const uint8_t *p, int64_t left, uint32_t *cp) {
    uint8_t c = p[0];
    if (c < 0x80) {
        *cp = c;
        return 1;
    }
    int len;
    uint32_t v, min;
    if ((c & 0xE0) == 0xC0) {
        len = 2, v = c & 0x1F, min = 0x80;
    } else if ((c & 0xF0) == 0xE0) {
        len = 3, v = c & 0x0F, min = 0x800;
    } else if ((c & 0xF8) == 0xF0) {
        len = 4, v = c & 0x07, min = 0x10000;
    } else {
        return 0;
    }
    if (left < len) return 0;
    for (int k = 1; k < len; k++) {
        if ((p[k] & 0xC0) != 0x80) return 0;
        v = (v << 6) | (p[k] & 0x3F);
    }
    if (v < min || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) return 0;
    *cp = v;
    return len;
}

/* Decodes the JSON string at s[i] == '"' as Python's strict json.loads does: its bytes into out (*out_len of them)
 * and its code points into cps (*n_cps of them), when either is non-NULL. Returns the index after the closing
 * quote, or -1 for a string strict json.loads refuses (a raw control character, an unknown escape, bad UTF-8). */
BMJ_CROSS_UNIT int64_t decode_string(const uint8_t *s, int64_t n, int64_t i, uint8_t *out, int64_t *out_len,
                                     uint32_t *cps, int64_t *n_cps) {
    int64_t o = 0, c = 0;
    if (i >= n || s[i] != '"') return -1;
    for (i++; i < n;) {
        uint8_t ch = s[i];
        uint32_t cp;
        if (ch == '"') {
            if (out_len) *out_len = o;
            if (n_cps) *n_cps = c;
            return i + 1;
        }
        if (ch < 0x20) return -1;
        if (ch == '\\') {
            if (i + 1 >= n) return -1;
            uint8_t e = s[i + 1];
            i += 2;
            switch (e) {
            case '"': cp = '"'; break;
            case '\\': cp = '\\'; break;
            case '/': cp = '/'; break;
            case 'b': cp = '\b'; break;
            case 'f': cp = '\f'; break;
            case 'n': cp = '\n'; break;
            case 'r': cp = '\r'; break;
            case 't': cp = '\t'; break;
            case 'u': {
                if (i + 4 > n || !hex4(s + i, &cp)) return -1;
                i += 4;
                uint32_t low;
                /* A high surrogate followed by an escaped low one is one code point, as json.loads joins them. */
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= n && s[i] == '\\' && s[i + 1] == 'u' &&
                    hex4(s + i + 2, &low) && low >= 0xDC00 && low <= 0xDFFF) {
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    i += 6;
                }
                break;
            }
            default: return -1;
            }
        } else {
            int len = utf8_one(s + i, n - i, &cp);
            if (!len) return -1;
            i += len;
        }
        if (out) o += put_utf8(out + o, cp);
        else o += cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
        if (cps) cps[c] = cp;
        c++;
    }
    return -1;
}

#endif

#if BMJ_UNIT_HOLDS(3)
/* A plain JSON integer at s[i] (an optional minus, then 0 or a digit run not starting with 0), followed by white
 * space, ',' or the container's end: its value and the index after it; -1 for anything else or past int64. */
static int64_t read_integer(const uint8_t *s, int64_t n, int64_t i, int64_t *value) {
    int negative = i < n && s[i] == '-';
    if (negative) i++;
    if (i >= n || s[i] < '0' || s[i] > '9') return -1;
    if (s[i] == '0' && i + 1 < n && s[i + 1] >= '0' && s[i + 1] <= '9') return -1;
    uint64_t v = 0;
    for (; i < n && s[i] >= '0' && s[i] <= '9'; i++) {
        if (v > (UINT64_MAX - 9) / 10) return -1;
        v = v * 10 + (uint64_t)(s[i] - '0');
    }
    if (i < n && (s[i] == '.' || s[i] == 'e' || s[i] == 'E')) return -1;
    if (v > (uint64_t)INT64_MAX + (negative ? 1u : 0u)) return -1;
    *value = negative ? (int64_t)(0 - v) : (int64_t)v;
    return i;
}

#endif

#if BMJ_UNIT_HOLDS(1) || BMJ_UNIT_HOLDS(2) || BMJ_UNIT_HOLDS(3)
static uint64_t hash_bytes(const uint8_t *p, int64_t len) {
    uint64_t h = 1469598103934665603ULL;
    for (int64_t k = 0; k < len; k++) {
        h ^= p[k];
        h *= 1099511628211ULL;
    }
    return h ^ (h >> 29);
}
#endif

#if BMJ_UNIT_HOLDS(1) || BMJ_UNIT_HOLDS(2)
/* The entry index holding name[0:len], or -1. */
static int64_t index_find(const bpe_model_json_t *m, const uint8_t *name, int64_t len) {
    uint64_t mask = (uint64_t)m->n_slots - 1;
    for (uint64_t at = hash_bytes(name, len) & mask;; at = (at + 1) & mask) {
        int64_t slot = m->slots[at];
        if (slot == 0) return -1;
        int64_t e = slot - 1, a = m->name_offsets[e], b = m->name_offsets[e + 1];
        if (b - a == len && memcmp(m->names + a, name, (size_t)len) == 0) return e;
    }
}
#endif

#if BMJ_UNIT_HOLDS(3)
/* Inserts entry e; 0 where its name is already there. */
static int index_insert(bpe_model_json_t *m, int64_t e) {
    const uint8_t *name = m->names + m->name_offsets[e];
    int64_t len = m->name_offsets[e + 1] - m->name_offsets[e];
    uint64_t mask = (uint64_t)m->n_slots - 1;
    for (uint64_t at = hash_bytes(name, len) & mask;; at = (at + 1) & mask) {
        int64_t slot = m->slots[at];
        if (slot == 0) {
            m->slots[at] = e + 1;
            return 1;
        }
        int64_t o = slot - 1, a = m->name_offsets[o], b = m->name_offsets[o + 1];
        if (b - a == len && memcmp(m->names + a, name, (size_t)len) == 0) return 0;
    }
}

BMJ_CROSS_UNIT int32_t read_vocab(const uint8_t *s, int64_t start, int64_t end, bpe_model_json_t *m) {
    int64_t span = end - start, cap = span / 4 + 2;
    m->names = malloc((size_t)span + 1);
    m->code_points = malloc(sizeof(uint32_t) * ((size_t)span + 1));
    m->name_offsets = malloc(sizeof(int64_t) * (size_t)cap);
    m->code_point_offsets = malloc(sizeof(int64_t) * (size_t)cap);
    m->ids = malloc(sizeof(int64_t) * (size_t)cap);
    if (!m->names || !m->code_points || !m->name_offsets || !m->code_point_offsets || !m->ids) return BMJ_NOMEM;
    int64_t i = skip_ws(s, end, start), e = 0, o = 0, c = 0;
    m->name_offsets[0] = m->code_point_offsets[0] = 0;
    if (i >= end || s[i] != '{') return BMJ_UNSUPPORTED;
    i = skip_ws(s, end, i + 1);
    if (i < end && s[i] == '}') {
        i++;
    } else {
        for (;;) {
            int64_t len, cps;
            if (e + 1 >= cap) return BMJ_UNSUPPORTED;
            i = decode_string(s, end, i, m->names + o, &len, m->code_points + c, &cps);
            if (i < 0) return BMJ_UNSUPPORTED;
            i = skip_ws(s, end, i);
            if (i >= end || s[i] != ':') return BMJ_UNSUPPORTED;
            i = read_integer(s, end, skip_ws(s, end, i + 1), &m->ids[e]);
            if (i < 0) return BMJ_UNSUPPORTED;
            o += len, c += cps, e++;
            m->name_offsets[e] = o;
            m->code_point_offsets[e] = c;
            i = skip_ws(s, end, i);
            if (i < end && s[i] == ',') {
                i = skip_ws(s, end, i + 1);
                continue;
            }
            if (i < end && s[i] == '}') {
                i++;
                break;
            }
            return BMJ_UNSUPPORTED;
        }
    }
    if (skip_ws(s, end, i) != end) return BMJ_UNSUPPORTED;
    m->n_entries = e;
    /* Give back what the span's bound reserved beyond the names and code points read. */
    uint8_t *names = realloc(m->names, (size_t)o + 1);
    uint32_t *code_points = realloc(m->code_points, sizeof(uint32_t) * ((size_t)c + 1));
    if (names) m->names = names;
    if (code_points) m->code_points = code_points;
    for (m->n_slots = 16; m->n_slots < 2 * e; m->n_slots *= 2) {}
    m->slots = calloc((size_t)m->n_slots, sizeof(int64_t));
    if (!m->slots) return BMJ_NOMEM;
    for (int64_t k = 0; k < e; k++) {
        if (!index_insert(m, k)) return BMJ_UNSUPPORTED; /* a duplicate name: json.loads keeps the last value */
    }
    return BMJ_OK;
}

#endif

#if BMJ_UNIT_HOLDS(1)
typedef struct {
    const bpe_model_json_t *m;
    const uint8_t *names;   /* the merges' names back to back, each left name right before its right name */
    const int64_t *bounds;  /* per merge: left start, left end (= right start), right end */
    int64_t first, last;
    int64_t missing;        /* the first merge in [first, last) naming a token outside the vocabulary, or -1 */
} merge_task_t;

static void *map_merges(void *arg) {
    merge_task_t *t = arg;
    const bpe_model_json_t *m = t->m;
    t->missing = -1;
    for (int64_t k = t->first; k < t->last; k++) {
        const int64_t *b = t->bounds + 3 * k;
        int64_t left = index_find(m, t->names + b[0], b[1] - b[0]);
        int64_t right = index_find(m, t->names + b[1], b[2] - b[1]);
        int64_t merged = index_find(m, t->names + b[0], b[2] - b[0]); /* left + right, as they lie */
        if (left < 0 || right < 0 || merged < 0) {
            t->missing = k;
            break;
        }
        m->merges[k] = m->ids[left];
        m->merges[m->n_merges + k] = m->ids[right];
        m->merges[2 * m->n_merges + k] = m->ids[merged];
    }
    return NULL;
}

/* Reads the merges' array at s[start:end] into *text, which is cleared, its buffers freed, where it is not read. */
BMJ_CROSS_UNIT int32_t parse_merges(const uint8_t *s, int64_t start, int64_t end, merge_text_t *text) {
    int64_t span = end - start, cap = span / 4 + 2;
    uint8_t *names = malloc((size_t)span + 1);
    int64_t *bounds = malloc(sizeof(int64_t) * 3 * (size_t)cap);
    int32_t status = BMJ_UNSUPPORTED;
    int64_t i = skip_ws(s, end, start), k = 0, o = 0;
    if (!names || !bounds) {
        status = BMJ_NOMEM;
        goto done;
    }
    if (i >= end || s[i] != '[') goto done;
    i = skip_ws(s, end, i + 1);
    if (i < end && s[i] == ']') {
        i++;
    } else {
        for (;;) {
            int64_t len, a_len;
            if (k + 1 >= cap) goto done;
            int64_t *b = bounds + 3 * k;
            b[0] = o;
            if (i < end && s[i] == '[') {
                /* ["left", "right"] */
                i = decode_string(s, end, skip_ws(s, end, i + 1), names + o, &len, NULL, NULL);
                if (i < 0) goto done;
                o += len;
                b[1] = o;
                i = skip_ws(s, end, i);
                if (i >= end || s[i] != ',') goto done;
                i = decode_string(s, end, skip_ws(s, end, i + 1), names + o, &len, NULL, NULL);
                if (i < 0) goto done;
                o += len;
                i = skip_ws(s, end, i);
                if (i >= end || s[i] != ']') goto done;
                i++;
            } else {
                /* "left right", split at its first space */
                i = decode_string(s, end, i, names + o, &len, NULL, NULL);
                if (i < 0) goto done;
                uint8_t *space = memchr(names + o, ' ', (size_t)len);
                if (!space) goto done;
                a_len = space - (names + o);
                memmove(space, space + 1, (size_t)(len - a_len - 1));
                b[1] = o + a_len;
                o += len - 1;
            }
            b[2] = o;
            k++;
            i = skip_ws(s, end, i);
            if (i < end && s[i] == ',') {
                i = skip_ws(s, end, i + 1);
                continue;
            }
            if (i < end && s[i] == ']') {
                i++;
                break;
            }
            goto done;
        }
    }
    if (skip_ws(s, end, i) != end) goto done;
    *text = (merge_text_t){names, bounds, k};
    return BMJ_OK;
done:
    free(names);
    free(bounds);
    *text = (merge_text_t){NULL, NULL, 0};
    return status;
}

/* Looks the merges of *text up in m's vocabulary on n_threads threads into m->merges, then frees and clears *text. */
BMJ_CROSS_UNIT int32_t map_merge_text(merge_text_t *text, int32_t n_threads, bpe_model_json_t *m) {
    uint8_t *names = text->names;
    int64_t *bounds = text->bounds, k = text->count;
    int32_t status = BMJ_NOMEM;
    m->n_merges = k;
    m->merges = malloc(sizeof(int64_t) * 3 * (size_t)(k ? k : 1));
    if (!m->merges) goto done;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 64) n_threads = 64;
    if ((int64_t)n_threads > k / 4096 + 1) n_threads = (int32_t)(k / 4096 + 1);
    merge_task_t tasks[64];
    pthread_t threads[64];
    int started[64] = {0};
    for (int32_t t = 0; t < n_threads; t++) {
        tasks[t] = (merge_task_t){m, names, bounds, k * t / n_threads, k * (t + 1) / n_threads, -1};
        started[t] = t > 0 && pthread_create(&threads[t], NULL, map_merges, &tasks[t]) == 0;
    }
    for (int32_t t = 0; t < n_threads; t++) {
        if (!started[t]) map_merges(&tasks[t]);
    }
    m->first_missing_merge = -1;
    status = BMJ_OK;
    for (int32_t t = 0; t < n_threads; t++) {
        if (started[t]) pthread_join(threads[t], NULL);
        if (m->first_missing_merge < 0 && tasks[t].missing >= 0) m->first_missing_merge = tasks[t].missing;
    }
done:
    free(names);
    free(bounds);
    *text = (merge_text_t){NULL, NULL, 0};
    return status;
}

#endif

#if BMJ_UNIT_HOLDS(2)
/* The start of the first value named key in the object at s[i] == '{' (after white space), or -1 where the object does
 * not scan as far: only the values before it are skipped, nothing after it is checked. */
static int64_t first_value_of(const uint8_t *s, int64_t n, int64_t i, const char *key) {
    if (i >= n || s[i] != '{') return -1;
    i = skip_ws(s, n, i + 1);
    for (;;) {
        int64_t key_end;
        int found = is_key(s, n, i, key, &key_end);
        if (key_end < 0) return -1;
        i = skip_ws(s, n, key_end);
        if (i >= n || s[i] != ':') return -1;
        int64_t start = skip_ws(s, n, i + 1);
        if (found) return start;
        int64_t end = value_end(s, n, start);
        if (end < 0) return -1;
        i = skip_ws(s, n, end);
        if (i >= n || s[i] != ',') return -1;
        i = skip_ws(s, n, i + 1);
    }
}

typedef struct {
    const uint8_t *s;
    int64_t n, at, end, vocab[2], merges[2];
} model_scan_t;

static void *scan_model(void *arg) {
    model_scan_t *t = arg;
    t->end = object_spans(t->s, t->n, t->at, "vocab", t->vocab, "merges", t->merges);
    return NULL;
}

typedef struct {
    const uint8_t *s;
    int64_t start, end;
    bpe_model_json_t *m;
    int32_t status;
} vocab_read_t;

static void *read_vocab_on_thread(void *arg) {
    vocab_read_t *t = arg;
    t->status = read_vocab(t->s, t->start, t->end, t->m);
    return NULL;
}

int32_t bpe_model_json_read(const uint8_t *json, int64_t n, int32_t n_threads, bpe_model_json_t *out) {
    memset(out, 0, sizeof(*out));
    out->vocab_start = out->vocab_end = out->merges_start = out->merges_end = -1;
    out->first_missing_merge = -1;
    int64_t model[2], unused[2];
    int64_t i = skip_ws(json, n, 0);
    /* The model object is scanned on a second thread while this one scans the whole top level; their results are
     * taken in the order the scans would run one after the other, so the answer is the same. */
    model_scan_t scan = {json, n, first_value_of(json, n, i, "model"), -1, {-1, -1}, {-1, -1}};
    pthread_t scanner;
    int scanned = scan.at >= 0 && json[scan.at] == '{' && pthread_create(&scanner, NULL, scan_model, &scan) == 0;
    int64_t end = object_spans(json, n, i, "model", model, NULL, unused);
    if (scanned) pthread_join(scanner, NULL);
    if (end == -2) return BMJ_UNSUPPORTED;
    if (end < 0) return BMJ_UNSUPPORTED;
    if (skip_ws(json, n, end) != n) return BMJ_UNSUPPORTED;
    if (model[0] < 0 || json[model[0]] != '{') return BMJ_NOT_FOUND;
    if (!scanned || scan.at != model[0]) {
        scan.at = model[0];
        scan_model(&scan);
    }
    if (scan.end == -2) return BMJ_UNSUPPORTED;
    if (scan.end < 0) return BMJ_UNSUPPORTED;
    const int64_t *vocab = scan.vocab, *merges = scan.merges;
    if (vocab[0] < 0 || merges[0] < 0) return BMJ_NOT_FOUND;
    out->vocab_start = vocab[0], out->vocab_end = vocab[1];
    out->merges_start = merges[0], out->merges_end = merges[1];
    /* The vocabulary is read on a second thread while this one reads the merges' names; the merges are looked up once
     * both are read, and the vocabulary's status comes first, as when the vocabulary was read before the merges. */
    vocab_read_t words = {json, vocab[0], vocab[1], out, BMJ_UNSUPPORTED};
    pthread_t reader;
    int read_apart = pthread_create(&reader, NULL, read_vocab_on_thread, &words) == 0;
    merge_text_t text;
    int32_t merges_status = parse_merges(json, merges[0], merges[1], &text);
    if (read_apart) {
        pthread_join(reader, NULL);
    } else {
        read_vocab_on_thread(&words);
    }
    int32_t status = words.status;
    if (status == BMJ_OK) status = merges_status;
    if (status == BMJ_OK) status = map_merge_text(&text, n_threads, out);
    free(text.names);
    free(text.bounds);
    if (status != BMJ_OK) {
        bpe_model_json_free(out);
        out->vocab_start = vocab[0], out->vocab_end = vocab[1];
        out->merges_start = merges[0], out->merges_end = merges[1];
    }
    return status;
}

int32_t bpe_model_json_find(const bpe_model_json_t *m, const uint8_t *name, int64_t len, int64_t *id) {
    if (!m || !m->slots) return 0;
    int64_t e = index_find(m, name, len);
    if (e < 0) return 0;
    *id = m->ids[e];
    return 1;
}

void bpe_model_json_free(bpe_model_json_t *m) {
    if (!m) return;
    free(m->names);
    free(m->name_offsets);
    free(m->code_points);
    free(m->code_point_offsets);
    free(m->ids);
    free(m->merges);
    free(m->slots);
    int64_t missing = m->first_missing_merge;
    memset(m, 0, sizeof(*m));
    m->first_missing_merge = missing;
}
#endif

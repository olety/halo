/* Byte-level BPE with the Qwen2 pre-tokenizer regex, for the parts of a batch of texts that hold only ASCII and simple
 * characters (U+00A0-U+00FF, U+2010-U+2027, U+2030-U+205E: NFC-stable, combining class 0). The parts around any other
 * character come back to the caller as spans, for the Rust tokenizer to encode, and bpe_gather splices them in. A cut
 * at k (0 < k < n), where t[k-1] is an ASCII letter or digit, t[k] is ASCII and not both are letters, is one no regex
 * match holds across, no lookahead reads past and NFC leaves alone, so a text's ids are those of its two sides apart.
 * A text that holds an added token is one span. Ids follow tokenizers' (rank, position) merge queue and stale-entry
 * rule. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CACHE_SLOTS (1 << 16)
#define CACHE_KEY_MAX 32
#define CACHE_IDS_MAX 7

enum { LETTER = 1, DIGIT, SPACE, NEWLINE, OTHER, HIGH };

typedef struct { uint64_t key; int32_t rank, merged; } merge_entry;
typedef struct { uint8_t key_len, n_ids; int32_t ids[CACHE_IDS_MAX]; uint8_t key[CACHE_KEY_MAX]; } cache_slot;
typedef struct { int32_t id, prev, next, len; } symbol;
typedef struct { int32_t rank, pos, merged; } queued_merge;

typedef struct {
    uint8_t byte_class[256], latin1_class[96];  /* latin1_class: U+00A0-U+00FF */
    int32_t byte_ids[256];
    merge_entry *merges;
    uint64_t merge_mask;
    uint8_t *added, added_first[256];
    int32_t *added_offsets, n_added, single_first;  /* the one first byte all added tokens share, else -1 */
    cache_slot *cache;
    int32_t *ids;
    int64_t n_ids, ids_cap;
    int64_t *rows, rows_cap;  /* entries per row of the last batch */
    int64_t *spans, n_spans, spans_cap;  /* (start, end) byte pairs of the last batch */
    symbol *symbols;
    queued_merge *queue;
    int64_t symbols_cap, queue_cap;
} bpe_model;

static uint64_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

static uint64_t hash_bytes(const uint8_t *p, int64_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n, v;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        memcpy(&v, p + i, 8);
        h = (h ^ v) * 0xff51afd7ed558ccdULL;
    }
    v = 0;
    memcpy(&v, p + i, (size_t)(n - i));
    return mix(h ^ v);
}

static void *reserve(void *p, int64_t *cap, int64_t need, size_t item) {
    if (need <= *cap) return p;
    int64_t n = *cap ? *cap : 4096;
    while (n < need) n *= 2;
    p = realloc(p, (size_t)n * item);
    if (!p) abort();
    *cap = n;
    return p;
}

static const merge_entry *find_merge(const bpe_model *m, int32_t left, int32_t right) {
    uint64_t key = (uint64_t)(uint32_t)left << 32 | (uint32_t)right;
    for (uint64_t h = mix(key) & m->merge_mask;; h = (h + 1) & m->merge_mask) {
        if (m->merges[h].key == key) return &m->merges[h];
        if (m->merges[h].key == UINT64_MAX) return NULL;
    }
}

static void push_id(bpe_model *m, int32_t id) {
    m->ids = reserve(m->ids, &m->ids_cap, m->n_ids + 1, sizeof(int32_t));
    m->ids[m->n_ids++] = id;
}

static int before(queued_merge a, queued_merge b) { return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos); }

static void queue_push(queued_merge *q, int64_t *n, queued_merge x) {
    int64_t i = (*n)++;
    for (; i > 0 && before(x, q[(i - 1) / 2]); i = (i - 1) / 2) q[i] = q[(i - 1) / 2];
    q[i] = x;
}

static queued_merge queue_pop(queued_merge *q, int64_t *n) {
    queued_merge top = q[0], last = q[--*n];
    int64_t i = 0;
    for (int64_t child; (child = 2 * i + 1) < *n; i = child) {
        if (child + 1 < *n && before(q[child + 1], q[child])) child++;
        if (!before(q[child], last)) break;
        q[i] = q[child];
    }
    q[i] = last;
    return top;
}

static void push_merge(const bpe_model *m, queued_merge *q, int64_t *n, int32_t pos, int32_t left, int32_t right) {
    const merge_entry *e = find_merge(m, left, right);
    if (e) queue_push(q, n, (queued_merge){e->rank, pos, e->merged});
}

static void merge_word(bpe_model *m, const uint8_t *p, int64_t n) {
    m->symbols = reserve(m->symbols, &m->symbols_cap, n, sizeof(symbol));
    m->queue = reserve(m->queue, &m->queue_cap, 3 * n, sizeof(queued_merge));
    symbol *s = m->symbols;
    int64_t queued = 0;
    for (int64_t i = 0; i < n; i++)
        s[i] = (symbol){m->byte_ids[p[i]], (int32_t)i - 1, i + 1 < n ? (int32_t)i + 1 : -1, 1};
    for (int64_t i = 0; i + 1 < n; i++) push_merge(m, m->queue, &queued, (int32_t)i, s[i].id, s[i + 1].id);
    while (queued > 0) {
        queued_merge top = queue_pop(m->queue, &queued);
        symbol *cur = &s[top.pos];
        if (cur->len == 0 || cur->next == -1) continue;
        const merge_entry *e = find_merge(m, cur->id, s[cur->next].id);
        if (!e || e->merged != top.merged) continue;
        symbol *right = &s[cur->next];
        cur->id = top.merged;
        cur->len += right->len;
        cur->next = right->next;
        right->len = 0;
        if (cur->next != -1) s[cur->next].prev = top.pos;
        if (cur->prev != -1) push_merge(m, m->queue, &queued, cur->prev, s[cur->prev].id, cur->id);
        if (cur->next != -1) push_merge(m, m->queue, &queued, top.pos, cur->id, s[cur->next].id);
    }
    for (int32_t i = 0; i != -1; i = s[i].next) push_id(m, s[i].id);
}

static void emit_word(bpe_model *m, const uint8_t *p, int64_t n) {
    if (n == 1) {
        push_id(m, m->byte_ids[p[0]]);
        return;
    }
    if (n > CACHE_KEY_MAX) {
        merge_word(m, p, n);
        return;
    }
    cache_slot *slot = &m->cache[hash_bytes(p, n) & (CACHE_SLOTS - 1)];
    if (slot->key_len == n && memcmp(slot->key, p, (size_t)n) == 0) {
        m->ids = reserve(m->ids, &m->ids_cap, m->n_ids + slot->n_ids, sizeof(int32_t));
        memcpy(m->ids + m->n_ids, slot->ids, sizeof(int32_t) * slot->n_ids);
        m->n_ids += slot->n_ids;
        return;
    }
    int64_t first = m->n_ids;
    merge_word(m, p, n);
    if (m->n_ids - first <= CACHE_IDS_MAX) {
        slot->key_len = (uint8_t)n;
        slot->n_ids = (uint8_t)(m->n_ids - first);
        memcpy(slot->key, p, (size_t)n);
        memcpy(slot->ids, m->ids + first, sizeof(int32_t) * slot->n_ids);
    }
}

/* The regex class of the character at t[i] (i < e), and its byte length in *len: an ASCII one by byte_class, a simple
 * one by latin1_class or as OTHER (all of U+2010-U+2027 and U+2030-U+205E); any other character is HIGH. */
static uint8_t char_class(const bpe_model *m, const uint8_t *t, int64_t i, int64_t e, int64_t *len) {
    *len = 1;
    if (t[i] < 0x80) return m->byte_class[t[i]];
    if ((t[i] == 0xC2 || t[i] == 0xC3) && i + 1 < e && (t[i] == 0xC3 || t[i + 1] >= 0xA0)) {
        *len = 2;
        return m->latin1_class[((t[i] & 0x1F) << 6 | (t[i + 1] & 0x3F)) - 0xA0];
    }
    if (t[i] == 0xE2 && i + 2 < e) {
        uint32_t c = 0x2000 | (uint32_t)(t[i + 1] & 0x3F) << 6 | (t[i + 2] & 0x3F);
        if ((c >= 0x2010 && c <= 0x2027) || (c >= 0x2030 && c <= 0x205E)) {
            *len = 3;
            return OTHER;
        }
    }
    return HIGH;
}

static uint8_t class_at(const bpe_model *m, const uint8_t *t, int64_t i, int64_t e) {
    int64_t len;
    return i < e ? char_class(m, t, i, e, &len) : 0;
}

/* (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * over t[s:e], read as a whole string of ASCII and simple characters, stepping by whole characters. */
static void encode_region(bpe_model *m, const uint8_t *t, int64_t s, int64_t e) {
    for (int64_t i = s, j, n, step; i < e; i = j) {
        uint8_t c = t[i], d = i + 1 < e ? t[i + 1] | 0x20 : 0, d2 = i + 2 < e ? t[i + 2] | 0x20 : 0;
        uint8_t k = char_class(m, t, i, e, &n), next = class_at(m, t, i + n, e);
        if (c == '\'' && (d == 's' || d == 't' || d == 'm' || d == 'd')) {
            j = i + 2;
        } else if (c == '\'' && ((d == 'r' && d2 == 'e') || (d == 'v' && d2 == 'e') || (d == 'l' && d2 == 'l'))) {
            j = i + 3;
        } else if (k == LETTER || ((k == SPACE || k == OTHER) && next == LETTER)) {
            for (j = i + n; j < e && char_class(m, t, j, e, &step) == LETTER; j += step) {}
        } else if (k == DIGIT) {
            j = i + n;
        } else if (k == OTHER || (c == ' ' && next == OTHER)) {
            for (j = i + n; j < e && char_class(m, t, j, e, &step) == OTHER; j += step) {}
            while (j < e && m->byte_class[t[j]] == NEWLINE) j++;
        } else {
            int64_t last_newline = -1, last = i;
            for (j = i; j < e && (k = char_class(m, t, j, e, &step), k == SPACE || k == NEWLINE); last = j, j += step)
                if (k == NEWLINE) last_newline = j;
            if (last_newline != -1) j = last_newline + 1;
            else if (j < e && last > i) j = last;
            if (j == i) abort();  /* unreachable: a region holds ASCII and simple characters only */
        }
        emit_word(m, t + i, j - i);
    }
}

static int is_cut(const bpe_model *m, const uint8_t *t, int64_t k) {
    uint8_t a = m->byte_class[t[k - 1]], b = m->byte_class[t[k]];
    return b != HIGH && (a == LETTER || a == DIGIT) && !(a == LETTER && b == LETTER);
}

static int holds_added_token(const bpe_model *m, const uint8_t *t, int64_t n) {
    for (int64_t i = 0; m->n_added && i < n; i++) {
        if (m->single_first >= 0) {
            const uint8_t *hit = memchr(t + i, m->single_first, (size_t)(n - i));
            if (!hit) return 0;
            i = hit - t;
        } else if (!m->added_first[t[i]]) {
            continue;
        }
        for (int32_t a = 0; a < m->n_added; a++) {
            int64_t len = m->added_offsets[a + 1] - m->added_offsets[a];
            if (len && len <= n - i && memcmp(t + i, m->added + m->added_offsets[a], (size_t)len) == 0) return 1;
        }
    }
    return 0;
}

static void push_span(bpe_model *m, int64_t start, int64_t end) {
    m->spans = reserve(m->spans, &m->spans_cap, 2 * m->n_spans + 2, sizeof(int64_t));
    m->spans[2 * m->n_spans] = start;
    m->spans[2 * m->n_spans + 1] = end;
    push_id(m, (int32_t)(-++m->n_spans));
}

static void encode_text(bpe_model *m, const uint8_t *data, int64_t base, int64_t n) {
    const uint8_t *t = data + base;
    if (n >= INT32_MAX || holds_added_token(m, t, n)) {
        push_span(m, base, base + n);
        return;
    }
    for (int64_t start = 0;;) {
        int64_t high = start, len;
        while (high < n && char_class(m, t, high, n, &len) != HIGH) high += len;
        if (high == n) {
            encode_region(m, t, start, n);
            return;
        }
        int64_t cut = high - 1;
        while (cut > start && !is_cut(m, t, cut)) cut--;
        encode_region(m, t, start, cut > start ? cut : start);
        int64_t end = high + 1;
        while (end < n && !is_cut(m, t, end)) end++;
        push_span(m, base + (cut > start ? cut : start), base + end);
        if (end == n) return;
        start = end;
    }
}

void bpe_free(bpe_model *m) {
    if (!m) return;
    free(m->merges); free(m->added); free(m->added_offsets); free(m->cache); free(m->ids); free(m->rows);
    free(m->spans); free(m->symbols); free(m->queue); free(m);
}

/* byte_ids: each byte's id; merges in rank order as (left, right, merged) ids; the added tokens' contents back to back
 * with their n_added + 1 offsets. A pair listed twice keeps its last rank, as tokenizers' merge map does. */
bpe_model *bpe_build(const int32_t *byte_ids, const int32_t *left, const int32_t *right, const int32_t *merged,
                     int64_t n_merges, const uint8_t *added, const int32_t *added_offsets, int32_t n_added) {
    bpe_model *m = calloc(1, sizeof(bpe_model));
    if (!m) return NULL;
    for (int c = 0; c < 256; c++) {
        int letter = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        m->byte_class[c] = c >= 0x80 ? HIGH : letter ? LETTER : (c >= '0' && c <= '9') ? DIGIT
                         : (c == '\r' || c == '\n') ? NEWLINE : (c == ' ' || (c >= '\t' && c <= '\f')) ? SPACE : OTHER;
        m->byte_ids[c] = byte_ids[c];
    }
    for (int c = 0xA0; c <= 0xFF; c++)  /* \p{L}: ª µ º and the letters but × ÷; \p{N}: ² ³ ¹ ¼ ½ ¾; White_Space: NBSP */
        m->latin1_class[c - 0xA0] = c == 0xA0 ? SPACE
                                  : c == 0xAA || c == 0xB5 || c == 0xBA || (c >= 0xC0 && c != 0xD7 && c != 0xF7) ? LETTER
                                  : c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE) ? DIGIT : OTHER;
    uint64_t cap = 2;
    while (cap < (uint64_t)n_merges * 2) cap *= 2;
    m->merges = malloc(cap * sizeof(merge_entry));
    m->added = malloc((size_t)added_offsets[n_added] + 1);
    m->added_offsets = malloc(sizeof(int32_t) * ((size_t)n_added + 1));
    m->cache = calloc(CACHE_SLOTS, sizeof(cache_slot));
    if (!m->merges || !m->added || !m->added_offsets || !m->cache) {
        bpe_free(m);
        return NULL;
    }
    m->merge_mask = cap - 1;
    memset(m->merges, 0xff, cap * sizeof(merge_entry));
    for (int64_t r = 0; r < n_merges; r++) {
        uint64_t key = (uint64_t)(uint32_t)left[r] << 32 | (uint32_t)right[r], h = mix(key) & m->merge_mask;
        while (m->merges[h].key != UINT64_MAX && m->merges[h].key != key) h = (h + 1) & m->merge_mask;
        m->merges[h] = (merge_entry){key, (int32_t)r, merged[r]};
    }
    memcpy(m->added, added, (size_t)added_offsets[n_added]);
    memcpy(m->added_offsets, added_offsets, sizeof(int32_t) * ((size_t)n_added + 1));
    m->n_added = n_added;
    m->single_first = -1;
    for (int32_t a = 0, distinct = 0; a < n_added; a++) {
        if (added_offsets[a + 1] == added_offsets[a]) continue;
        uint8_t first = added[added_offsets[a]];
        distinct += !m->added_first[first];
        m->added_first[first] = 1;
        m->single_first = distinct == 1 ? first : -2;
    }
    if (m->single_first == -2) m->single_first = -1;
    return m;
}

/* Encodes text r = data[offsets[r] : offsets[r + 1]] of n_rows; returns the number of entries, ids and spans. */
int64_t bpe_encode(bpe_model *m, const uint8_t *data, const int64_t *offsets, int64_t n_rows) {
    m->n_ids = m->n_spans = 0;
    m->rows = reserve(m->rows, &m->rows_cap, n_rows, sizeof(int64_t));
    for (int64_t r = 0; r < n_rows; r++) {
        int64_t first = m->n_ids;
        encode_text(m, data, offsets[r], offsets[r + 1] - offsets[r]);
        m->rows[r] = m->n_ids - first;
    }
    return m->n_ids;
}

/* The last batch's span count; with out, also its spans as (start, end) byte pairs. */
int64_t bpe_spans(const bpe_model *m, int64_t *out) {
    if (out && m->n_spans) memcpy(out, m->spans, sizeof(int64_t) * 2 * (size_t)m->n_spans);
    return m->n_spans;
}

/* The last batch's rows with each span's ids (span_ids[span_offsets[k] : span_offsets[k + 1]]) in place, each row
 * cut as Python's ids[:cap] cuts it (whole without has_cap) and followed by eos, a row left empty dropped. Returns
 * the rows written, their offsets in out_offsets, and the longest uncut row in longest. out holds
 * n_ids - n_spans + span_offsets[n_spans] + n_rows * n_eos ids. */
int64_t bpe_gather(const bpe_model *m, int64_t n_rows, const int64_t *span_offsets, const int32_t *span_ids,
                   int64_t cap, int32_t has_cap, const int32_t *eos, int64_t n_eos, int32_t *out,
                   int64_t *out_offsets, int64_t *longest) {
    int64_t kept = 0, pos = 0, at = 0;
    out_offsets[0] = 0;
    for (int64_t r = 0; r < n_rows; at += m->rows[r++]) {
        int64_t length = 0, row_start = pos;
        for (int64_t i = at; i < at + m->rows[r]; i++)
            length += m->ids[i] >= 0 ? 1 : span_offsets[-(int64_t)m->ids[i]] - span_offsets[-(int64_t)m->ids[i] - 1];
        if (length > *longest) *longest = length;
        int64_t keep = !has_cap ? length : cap >= 0 ? (cap < length ? cap : length)
                                         : (length + cap > 0 ? length + cap : 0);
        for (int64_t i = at; pos - row_start < keep; i++) {
            int64_t id = m->ids[i];
            if (id >= 0) {
                out[pos++] = (int32_t)id;
                continue;
            }
            int64_t first = span_offsets[-id - 1], n = span_offsets[-id] - first;
            if (n > keep - (pos - row_start)) n = keep - (pos - row_start);
            if (n > 0) memcpy(out + pos, span_ids + first, sizeof(int32_t) * (size_t)n);
            pos += n;
        }
        for (int64_t e = 0; e < n_eos; e++) out[pos++] = eos[e];
        if (pos > row_start) out_offsets[++kept] = pos;
    }
    return kept;
}

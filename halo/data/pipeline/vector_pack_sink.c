/* Exact BFD sequence packer with vectored Arrow IPC stream emission (HALO_PACK_VECTOR_SINK).
 * VP_UNITS bitmask (0 = whole file): unit 1 (1<<1) I/O + driver, unit 2 (1<<2) BFD planner (header-free). */
#ifndef VP_UNITS
#define VP_UNITS 0
#endif
#define VP_UNIT_HOLDS(u) (VP_UNITS == 0 || ((VP_UNITS >> (u)) & 1))
#if VP_UNITS == 0
#define VP_CROSS_UNIT static
#else
#define VP_CROSS_UNIT __attribute__((visibility("hidden")))
#endif
#if VP_UNIT_HOLDS(1) || !defined(__GNUC__) || defined(VP_USE_STD_HEADERS)
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#ifndef IOV_MAX
#define IOV_MAX 1024
#endif
#else
typedef __SIZE_TYPE__ size_t;
typedef __UINT8_TYPE__ uint8_t;
typedef __INT32_TYPE__ int32_t;
typedef __INT64_TYPE__ int64_t;
typedef __UINT64_TYPE__ uint64_t;
#ifndef NULL
#define NULL ((void *)0)
#endif
void *calloc(size_t, size_t) __attribute__((__nothrow__, __leaf__, __malloc__));
void *realloc(void *, size_t) __attribute__((__nothrow__, __leaf__));
void free(void *) __attribute__((__nothrow__, __leaf__));
#define memset __builtin_memset
#endif
#define IPC_ALIGNMENT 64

typedef struct {
    const uint8_t *values, *offsets;
    int64_t row_offset, num_rows, row_start;
    int32_t offset_width, value_width;
} vp_chunk_t;

typedef struct {
    int32_t batch_begin, batch_end;
    const char *partial_path, *final_path;
    int64_t out_rows, out_tokens;
    int32_t status, err_no;
} vp_task_t;

typedef struct {
    const vp_chunk_t *chunks;
    int32_t n_chunks;
    int64_t total_rows;
    int32_t seq_length, batch_rows, split_overflow, offset_width, value_width;
    const uint8_t *schema_msg;
    int64_t schema_msg_len;
    vp_task_t *tasks;
    int32_t n_tasks;
} vp_job_t;

typedef struct {
    const uint8_t *ptr;
    int32_t len;
} vp_span_t;

typedef struct {
    int32_t seq_length, n_words, n_sum;
    uint64_t *bits, *summary;
    int32_t *counts, *bucket_pos, *head, *tail;
} vp_bfd_t;

typedef struct {
    int32_t n_bins, cap;
    int32_t *buf; /* 7 contiguous cap-length arrays: tok_len, doc_cnt, doc_head, doc_tail, next_q, doc_next, sorted */
} vp_plan_t;

VP_CROSS_UNIT int bfd_init(vp_bfd_t *s, int32_t seq_length);
VP_CROSS_UNIT void bfd_free(vp_bfd_t *s);
VP_CROSS_UNIT int plan_ensure(vp_plan_t *p, int32_t need);
VP_CROSS_UNIT void plan_bfd_batch(vp_bfd_t *s, vp_plan_t *p, const vp_span_t *spans, int32_t n_docs);

#if VP_UNIT_HOLDS(1)
static inline int64_t align_up(int64_t n, int64_t a) { return (n + a - 1) & ~(a - 1); }

static inline int64_t read_off(const vp_chunk_t *c, int64_t idx) {
    return (c->offset_width == 4) ? ((const int32_t *)c->offsets)[idx] : ((const int64_t *)c->offsets)[idx];
}

static inline const vp_chunk_t *find_chunk(const vp_chunk_t *chunks, int32_t n_chunks, int64_t r, int32_t *hint) {
    int32_t c = *hint;
    while (c + 1 < n_chunks && r >= chunks[c].row_start + chunks[c].num_rows) c++;
    while (c > 0 && r < chunks[c].row_start) c--;
    *hint = c;
    return &chunks[c];
}

/* Build Arrow IPC V5 RecordBatch message header for (list/large_list input_ids, list seq_lengths), 0 nulls. */
static int64_t build_rb_header(
    uint8_t *buf, int64_t cur_off, int64_t rows, int64_t toks, int64_t docs, int32_t ow, int32_t vw, int64_t pads[4]
) {
    int64_t len1 = (rows + 1) * ow, off2 = align_up(len1, IPC_ALIGNMENT);
    int64_t len3 = toks * vw, off4 = align_up(off2 + len3, IPC_ALIGNMENT);
    int64_t len5 = (rows + 1) * 4, off6 = align_up(off4 + len5, IPC_ALIGNMENT);
    int64_t len7 = docs * ow, body_len = align_up(off6 + len7, IPC_ALIGNMENT);
    pads[0] = off2 - len1;
    pads[1] = off4 - (off2 + len3);
    pads[2] = off6 - (off4 + len5);
    pads[3] = body_len - (off6 + len7);

    int64_t total_hdr = align_up(cur_off + 8 + 288, IPC_ALIGNMENT) - cur_off;
    int32_t meta_size = (int32_t)(total_hdr - 8);
    memset(buf, 0, (size_t)total_hdr);

    uint32_t cont = 0xFFFFFFFFu, root = 16, hdr_u = 32, nodes_u = 12, bufs_u = 80, nn = 4, nb = 8;
    uint16_t msg_vt[6] = {12, 24, 4, 6, 8, 16}, rb_vt[5] = {10, 24, 8, 16, 20};
    int32_t msg_s = 12, rb_s = 16;
    int16_t ver = 4;
    int64_t nodes[8] = {rows, 0, toks, 0, rows, 0, docs, 0};
    int64_t bufs[16] = {0, 0, 0, len1, off2, 0, off2, len3, off4, 0, off4, len5, off6, 0, off6, len7};

    memcpy(buf, &cont, 4);
    memcpy(buf + 4, &meta_size, 4);
    uint8_t *fb = buf + 8;
    memcpy(fb + 0, &root, 4);
    memcpy(fb + 4, msg_vt, 12);
    memcpy(fb + 16, &msg_s, 4);
    memcpy(fb + 20, &ver, 2);
    fb[22] = 3;
    memcpy(fb + 24, &hdr_u, 4);
    memcpy(fb + 32, &body_len, 8);
    memcpy(fb + 40, rb_vt, 10);
    memcpy(fb + 56, &rb_s, 4);
    memcpy(fb + 64, &rows, 8);
    memcpy(fb + 72, &nodes_u, 4);
    memcpy(fb + 76, &bufs_u, 4);
    memcpy(fb + 84, &nn, 4);
    memcpy(fb + 88, nodes, 64);
    memcpy(fb + 156, &nb, 4);
    memcpy(fb + 160, bufs, 128);
    return total_hdr;
}

static int write_all_iov(int fd, struct iovec *iov, int count) {
    int idx = 0;
    while (idx < count) {
        int n = (count - idx > IOV_MAX) ? IOV_MAX : (count - idx);
        ssize_t w = writev(fd, iov + idx, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        size_t rem = (size_t)w;
        while (idx < count && rem > 0) {
            if (rem >= iov[idx].iov_len) {
                rem -= iov[idx++].iov_len;
            } else {
                iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
                iov[idx].iov_len -= rem;
                rem = 0;
            }
        }
    }
    return 0;
}

static int write_all_buf(int fd, const uint8_t *p, size_t n) {
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}
#endif

#if VP_UNIT_HOLDS(2)
VP_CROSS_UNIT int bfd_init(vp_bfd_t *s, int32_t seq_length) {
    s->seq_length = seq_length;
    s->n_words = (seq_length + 64) / 64;
    s->n_sum = (s->n_words + 63) / 64;
    s->bits = calloc((size_t)(s->n_words + s->n_sum), sizeof(uint64_t));
    s->counts = calloc((size_t)(seq_length + 1) * 4, sizeof(int32_t));
    if (!s->bits || !s->counts) return -1;
    s->summary = s->bits + s->n_words;
    s->bucket_pos = s->counts + (seq_length + 1);
    s->head = s->bucket_pos + (seq_length + 1);
    s->tail = s->head + (seq_length + 1);
    return 0;
}

VP_CROSS_UNIT void bfd_free(vp_bfd_t *s) {
    free(s->bits);
    free(s->counts);
}

static inline void bs_add(vp_bfd_t *s, int32_t v) {
    int32_t w = v >> 6;
    s->bits[w] |= 1ULL << (v & 63);
    s->summary[w >> 6] |= 1ULL << (w & 63);
}

static inline void bs_rem(vp_bfd_t *s, int32_t v) {
    int32_t w = v >> 6;
    if ((s->bits[w] &= ~(1ULL << (v & 63))) == 0) s->summary[w >> 6] &= ~(1ULL << (w & 63));
}

static inline int32_t bs_search(const vp_bfd_t *s, int32_t v) {
    int32_t w = v >> 6;
    uint64_t m = s->bits[w] & (~0ULL << (v & 63));
    if (m) return (w << 6) + __builtin_ctzll(m);
    int32_t sw = w >> 6, bit = (w & 63) + 1;
    if (bit < 64) {
        uint64_t sm = s->summary[sw] & (~0ULL << bit);
        if (sm) {
            int32_t w2 = (sw << 6) + __builtin_ctzll(sm);
            return (w2 << 6) + __builtin_ctzll(s->bits[w2]);
        }
    }
    for (int32_t k = sw + 1; k < s->n_sum; k++) {
        if (s->summary[k]) {
            int32_t w2 = (k << 6) + __builtin_ctzll(s->summary[k]);
            return (w2 << 6) + __builtin_ctzll(s->bits[w2]);
        }
    }
    return s->seq_length;
}

VP_CROSS_UNIT int plan_ensure(vp_plan_t *p, int32_t need) {
    if (need <= p->cap) return 0;
    int32_t cap = p->cap ? p->cap : 1024;
    while (cap < need) cap *= 2;
    int32_t *nb = realloc(p->buf, (size_t)cap * 7 * sizeof(int32_t));
    if (!nb) return -1;
    p->buf = nb;
    p->cap = cap;
    return 0;
}

VP_CROSS_UNIT void plan_bfd_batch(vp_bfd_t *s, vp_plan_t *p, const vp_span_t *spans, int32_t n_docs) {
    int32_t L = s->seq_length, cap = p->cap;
    p->n_bins = 0;
    if (n_docs == 0) return;

    int32_t *tok_len = p->buf, *doc_cnt = tok_len + cap, *doc_head = doc_cnt + cap;
    int32_t *doc_tail = doc_head + cap, *next_q = doc_tail + cap, *doc_next = next_q + cap, *sorted = doc_next + cap;

    for (int32_t i = 0; i < n_docs; i++) s->counts[spans[i].len]++;
    for (int32_t len = L, pos = 0; len >= 1; len--) {
        s->bucket_pos[len] = pos;
        pos += s->counts[len];
    }
    for (int32_t i = 0; i < n_docs; i++) sorted[s->bucket_pos[spans[i].len]++] = i;
    for (int32_t i = 0; i < n_docs; i++) s->counts[spans[i].len] = 0;

    memset(s->bits, 0, (size_t)(s->n_words + s->n_sum) * sizeof(uint64_t));
    bs_add(s, L);

    int32_t n_bins = 0;
    for (int32_t k = 0; k < n_docs; k++) {
        int32_t idx = sorted[k], len = spans[idx].len, space = bs_search(s, len), b;
        if (space < L) {
            b = s->head[space];
            int32_t nxt = next_q[b];
            s->head[space] = nxt;
            if (nxt < 0) {
                s->tail[space] = -1;
                bs_rem(s, space);
            }
        } else {
            b = n_bins++;
            tok_len[b] = doc_cnt[b] = 0;
            doc_head[b] = doc_tail[b] = -1;
        }
        doc_next[idx] = -1;
        if (doc_tail[b] < 0) doc_head[b] = idx;
        else doc_next[doc_tail[b]] = idx;
        doc_tail[b] = idx;
        doc_cnt[b]++;
        tok_len[b] += len;

        int32_t rem = space - len;
        if (rem > 0) {
            next_q[b] = -1;
            int32_t w = rem >> 6;
            uint64_t bit = 1ULL << (rem & 63);
            if (!(s->bits[w] & bit)) {
                s->head[rem] = s->tail[rem] = b;
                s->bits[w] |= bit;
                s->summary[w >> 6] |= 1ULL << (w & 63);
            } else {
                next_q[s->tail[rem]] = b;
                s->tail[rem] = b;
            }
        }
    }
    p->n_bins = n_bins;
}
#endif

#if VP_UNIT_HOLDS(1)
static int flush_record_batch(
    int fd, int64_t *cur_off, int32_t ow, int32_t vw, int64_t rows, int64_t toks, int64_t docs,
    const void *tok_off, const int32_t *doc_off32, const void *seq_lens,
    const struct iovec *tok_iov, int64_t iov_cnt, int append_eos
) {
    static const uint8_t ZEROS[IPC_ALIGNMENT] = {0}, EOS[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0};
    uint8_t rb_hdr[384];
    int64_t pads[4];
    int64_t hdr_len = build_rb_header(rb_hdr, *cur_off, rows, toks, docs, ow, vw, pads);

    struct iovec *all_iov = malloc((size_t)(iov_cnt + 12) * sizeof(struct iovec));
    if (!all_iov) return -2;
    int k = 0;
    all_iov[k++] = (struct iovec){rb_hdr, (size_t)hdr_len};
    all_iov[k++] = (struct iovec){(void *)tok_off, (size_t)(rows + 1) * (size_t)ow};
    if (pads[0]) all_iov[k++] = (struct iovec){(void *)ZEROS, (size_t)pads[0]};
    if (iov_cnt > 0) {
        memcpy(all_iov + k, tok_iov, (size_t)iov_cnt * sizeof(struct iovec));
        k += (int)iov_cnt;
    }
    if (pads[1]) all_iov[k++] = (struct iovec){(void *)ZEROS, (size_t)pads[1]};
    all_iov[k++] = (struct iovec){(void *)doc_off32, (size_t)(rows + 1) * 4};
    if (pads[2]) all_iov[k++] = (struct iovec){(void *)ZEROS, (size_t)pads[2]};
    if (docs > 0) all_iov[k++] = (struct iovec){(void *)seq_lens, (size_t)docs * (size_t)ow};
    if (pads[3]) all_iov[k++] = (struct iovec){(void *)ZEROS, (size_t)pads[3]};
    if (append_eos) all_iov[k++] = (struct iovec){(void *)EOS, 8};

    int rc = write_all_iov(fd, all_iov, k);
    free(all_iov);
    if (rc < 0) return -3;
    *cur_off += hdr_len + (rows + 1) * ow + pads[0] + toks * vw + pads[1]
        + (rows + 1) * 4 + pads[2] + docs * ow + pads[3] + (append_eos ? 8 : 0);
    return 0;
}

static inline int push_span(vp_span_t **spans, int32_t *n, int32_t *cap, const uint8_t *ptr, int32_t len) {
    if (*n >= *cap) {
        vp_span_t *ns = realloc(*spans, (size_t)(*cap * 2) * sizeof(vp_span_t));
        if (!ns) return -1;
        *spans = ns;
        *cap *= 2;
    }
    (*spans)[(*n)++] = (vp_span_t){ptr, len};
    return 0;
}

typedef struct {
    vp_job_t *job;
    int32_t task_idx;
} vp_thread_arg_t;

static void *shard_worker(void *arg) {
    static const uint8_t EOS[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0};
    vp_thread_arg_t *ta = (vp_thread_arg_t *)arg;
    vp_job_t *job = ta->job;
    vp_task_t *task = &job->tasks[ta->task_idx];

    int fd = open(task->partial_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        task->status = -1;
        task->err_no = errno;
        return NULL;
    }

    vp_bfd_t bfd = {0};
    vp_plan_t plan = {0};
    int32_t span_cap = job->batch_rows + 16;
    vp_span_t *spans = malloc((size_t)span_cap * sizeof(vp_span_t));
    int64_t est = (int64_t)(task->batch_end - task->batch_begin) * job->batch_rows;
    if (est < 16) est = 16;
    int64_t row_cap = est + 2, doc_cap = est + 16;
    size_t ow = (size_t)job->offset_width;
    uint8_t *tok_off = malloc((size_t)row_cap * ow), *seq_lens = malloc((size_t)doc_cap * ow);
    int32_t *doc_off32 = malloc((size_t)row_cap * sizeof(int32_t));
    struct iovec *tok_iov = malloc((size_t)(doc_cap + 16) * sizeof(struct iovec));
    if (bfd_init(&bfd, job->seq_length) < 0 || !spans || !tok_off || !doc_off32 || !seq_lens || !tok_iov) {
        task->status = -2;
        goto cleanup;
    }
    if (write_all_buf(fd, job->schema_msg, (size_t)job->schema_msg_len) < 0) {
        task->status = -3;
        task->err_no = errno;
        goto cleanup;
    }

    int64_t cur_off = job->schema_msg_len, shard_rows = 0, shard_toks = 0;
    int64_t acc_rows = 0, acc_toks = 0, acc_docs = 0, acc_iov = 0;
    int32_t chunk_hint = 0;
    int eos_written = 0;
    memset(tok_off, 0, ow);
    doc_off32[0] = 0;

    for (int32_t b = task->batch_begin; b < task->batch_end; b++) {
        int64_t r0 = (int64_t)b * job->batch_rows, r1 = r0 + job->batch_rows;
        if (r1 > job->total_rows) r1 = job->total_rows;

        int32_t n_spans = 0;
        int64_t batch_toks = 0;
        for (int64_t r = r0; r < r1; r++) {
            const vp_chunk_t *c = find_chunk(job->chunks, job->n_chunks, r, &chunk_hint);
            int64_t lr = (r - c->row_start) + c->row_offset;
            int64_t s0 = read_off(c, lr), raw_len = read_off(c, lr + 1) - s0;
            if (raw_len <= 0) continue;
            const uint8_t *base = c->values + s0 * job->value_width;
            for (int64_t off = 0; off < raw_len; ) {
                int64_t rem = raw_len - off;
                int32_t kept = (rem > job->seq_length) ? job->seq_length : (int32_t)rem;
                if (push_span(&spans, &n_spans, &span_cap, base + off * job->value_width, kept) < 0) {
                    task->status = -2;
                    goto cleanup;
                }
                batch_toks += kept;
                if (!job->split_overflow) break;
                off += kept;
            }
        }
        if (plan_ensure(&plan, n_spans) < 0) { task->status = -2; goto cleanup; }
        plan_bfd_batch(&bfd, &plan, spans, n_spans);

        if (acc_rows > 0 && (acc_docs + n_spans > INT32_MAX || (job->offset_width == 4 && acc_toks + batch_toks > INT32_MAX))) {
            int rc = flush_record_batch(
                fd, &cur_off, job->offset_width, job->value_width,
                acc_rows, acc_toks, acc_docs, tok_off, doc_off32, seq_lens, tok_iov, acc_iov, 0
            );
            if (rc < 0) { task->status = rc; task->err_no = errno; goto cleanup; }
            shard_rows += acc_rows;
            shard_toks += acc_toks;
            acc_rows = acc_toks = acc_docs = acc_iov = 0;
            memset(tok_off, 0, ow);
            doc_off32[0] = 0;
        }
        if (acc_rows + plan.n_bins + 2 > row_cap) {
            int64_t nc = (acc_rows + plan.n_bins + 2) * 2;
            uint8_t *nt = realloc(tok_off, (size_t)nc * ow);
            if (!nt) { task->status = -2; goto cleanup; }
            tok_off = nt;
            int32_t *nd = realloc(doc_off32, (size_t)nc * sizeof(int32_t));
            if (!nd) { task->status = -2; goto cleanup; }
            doc_off32 = nd;
            row_cap = nc;
        }
        if (acc_docs + n_spans + 16 > doc_cap) {
            int64_t nc = (acc_docs + n_spans + 16) * 2;
            uint8_t *nl = realloc(seq_lens, (size_t)nc * ow);
            if (!nl) { task->status = -2; goto cleanup; }
            seq_lens = nl;
            struct iovec *ni = realloc(tok_iov, (size_t)(nc + 16) * sizeof(struct iovec));
            if (!ni) { task->status = -2; goto cleanup; }
            tok_iov = ni;
            doc_cap = nc;
        }

        int32_t cap = plan.cap;
        const int32_t *tok_len = plan.buf, *doc_cnt = tok_len + cap, *doc_head = doc_cnt + cap;
        const int32_t *doc_next = plan.buf + 5 * cap;
        for (int32_t bin = 0; bin < plan.n_bins; bin++) {
            int64_t sl_pos = acc_docs;
            acc_toks += tok_len[bin];
            acc_docs += doc_cnt[bin];
            acc_rows++;
            if (job->offset_width == 4) ((int32_t *)tok_off)[acc_rows] = (int32_t)acc_toks;
            else ((int64_t *)tok_off)[acc_rows] = acc_toks;
            doc_off32[acc_rows] = (int32_t)acc_docs;
            for (int32_t d = doc_head[bin]; d >= 0; d = doc_next[d]) {
                const vp_span_t *sp = &spans[d];
                if (job->offset_width == 4) ((int32_t *)seq_lens)[sl_pos++] = sp->len;
                else ((int64_t *)seq_lens)[sl_pos++] = (int64_t)sp->len;
                size_t blen = (size_t)sp->len * (size_t)job->value_width;
                if (acc_iov > 0 &&
                    (uint8_t *)tok_iov[acc_iov - 1].iov_base + tok_iov[acc_iov - 1].iov_len == sp->ptr) {
                    tok_iov[acc_iov - 1].iov_len += blen;
                } else {
                    tok_iov[acc_iov++] = (struct iovec){(void *)sp->ptr, blen};
                }
            }
        }
    }

    if (acc_rows > 0) {
        int rc = flush_record_batch(
            fd, &cur_off, job->offset_width, job->value_width,
            acc_rows, acc_toks, acc_docs, tok_off, doc_off32, seq_lens, tok_iov, acc_iov, 1
        );
        if (rc < 0) { task->status = rc; task->err_no = errno; goto cleanup; }
        shard_rows += acc_rows;
        shard_toks += acc_toks;
        eos_written = 1;
    }
    if (!eos_written && write_all_buf(fd, EOS, 8) < 0) { task->status = -3; task->err_no = errno; goto cleanup; }
    if (close(fd) < 0) { fd = -1; task->status = -4; task->err_no = errno; goto cleanup; }
    fd = -1;
    if (rename(task->partial_path, task->final_path) < 0) { task->status = -5; task->err_no = errno; goto cleanup; }
    task->out_rows = shard_rows;
    task->out_tokens = shard_toks;
    task->status = 0;

cleanup:
    if (fd >= 0) close(fd);
    free(spans);
    free(tok_off);
    free(doc_off32);
    free(seq_lens);
    free(tok_iov);
    free(plan.buf);
    bfd_free(&bfd);
    return NULL;
}

int vector_pack_run(vp_job_t *job) {
    int32_t n = job->n_tasks;
    if (n <= 0) return 0;
    pthread_t *threads = calloc((size_t)n, sizeof(pthread_t));
    vp_thread_arg_t *args = calloc((size_t)n, sizeof(vp_thread_arg_t));
    if (!threads || !args) { free(threads); free(args); return -2; }
    for (int32_t i = 0; i < n; i++) {
        args[i] = (vp_thread_arg_t){job, i};
        if (i + 1 < n && pthread_create(&threads[i], NULL, shard_worker, &args[i]) != 0) {
            for (int32_t j = 0; j < i; j++) pthread_join(threads[j], NULL);
            free(threads); free(args);
            return -6;
        }
    }
    shard_worker(&args[n - 1]);
    for (int32_t i = 0; i + 1 < n; i++) pthread_join(threads[i], NULL);
    int rc = 0;
    for (int32_t i = 0; i < n; i++) {
        if (job->tasks[i].status != 0) rc = job->tasks[i].status;
    }
    free(threads);
    free(args);
    return rc;
}
#endif

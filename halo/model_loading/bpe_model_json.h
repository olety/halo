/* bpe_model_json.h: a tokenizers BPE model's "vocab" object and "merges" array read from the tokenizer's JSON
 * serialization outside the Python interpreter, for the C encoders' tables (byte_level_bpe.py, gemma_spm_bpe.py).
 *
 * Names are kept as the UTF-8 of their code points, a lone surrogate escape (\uD800-\uDFFF not paired as JSON pairs
 * it) as its own 3-byte sequence, so two names compare equal exactly when Python's json.loads gives equal str. JSON the
 * reader does not take (a duplicate name, an id that is not a plain integer, a merge that is neither two strings nor
 * one string holding a space, a string Python's strict json.loads refuses) returns BMJ_UNSUPPORTED: the caller then
 * parses the serialization in Python and gets that parser's answer. */
#ifndef BPE_MODEL_JSON_H
#define BPE_MODEL_JSON_H

#include <stdint.h>

#define BMJ_OK           0
#define BMJ_NOT_FOUND    1  /* no top-level "model" object holding both "vocab" and "merges" */
#define BMJ_UNSUPPORTED  2  /* JSON the reader does not take; parse it in Python */
#define BMJ_NOMEM       -1

typedef struct {
    /* Byte spans of the two values in the serialization, [start, end). */
    int64_t   vocab_start, vocab_end, merges_start, merges_end;
    /* The vocabulary in JSON order: names back to back, their code points back to back, and ids. */
    int64_t   n_entries;
    uint8_t  *names;
    int64_t  *name_offsets;        /* n_entries + 1 */
    uint32_t *code_points;
    int64_t  *code_point_offsets;  /* n_entries + 1 */
    int64_t  *ids;                 /* n_entries */
    /* The merges in rank order, duplicates kept: left ids, then right ids, then merged ids (3 * n_merges). */
    int64_t   n_merges;
    int64_t  *merges;
    int64_t   first_missing_merge; /* the first merge naming a token outside the vocabulary (merges then unset), or -1 */
    /* The names' hash index, for bpe_model_json_find. */
    int64_t  *slots;
    int64_t   n_slots;
} bpe_model_json_t;

/* Reads the model of the serialization json[0:n] into out (zeroed first); merge names are looked up on n_threads
 * threads. Returns BMJ_OK, BMJ_NOT_FOUND, BMJ_UNSUPPORTED or BMJ_NOMEM; out holds arrays only on BMJ_OK. */
int32_t bpe_model_json_read(const uint8_t *json, int64_t n, int32_t n_threads, bpe_model_json_t *out);

/* 1 and *id set where the vocabulary holds the name name[0:len] (in the reader's encoding), else 0. */
int32_t bpe_model_json_find(const bpe_model_json_t *m, const uint8_t *name, int64_t len, int64_t *id);

void bpe_model_json_free(bpe_model_json_t *m);

#endif

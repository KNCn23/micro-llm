/* micro-llm — a small transformer language model runtime in C99.
 *
 * Loads a .mllm file (float32 or int8 weights), tokenises text with the
 * model's byte-level BPE, and runs one token at a time with a KV cache.
 * Results match microllm/reference.py bit for bit (see README).
 */
#ifndef MICRO_LLM_H
#define MICRO_LLM_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    const float *f;        /* float32 weights, rows x cols, or NULL     */
    const int8_t *q;       /* int8 weights, rows x cols, or NULL        */
    const float *s;        /* per-row scales for q                      */
    int rows, cols;
} mllm_matrix;

typedef struct {
    const float *n1, *n2;
    mllm_matrix wq, wk, wv, wo, w1, w2;
} mllm_layer;

typedef struct {
    int vocab, dim, n_layers, n_heads, hidden, ctx, int8, eos;
    mllm_matrix tok;       /* embedding, also the tied output layer     */
    const float *pos, *nf;
    mllm_layer *layers;
    /* tokenizer */
    int n_merges;
    const uint16_t *merges;        /* n_merges x (left, right)            */
    int32_t *rank;                 /* vocab x vocab: merge rank or -1     */
    uint32_t *piece_off, *piece_len;
    unsigned char *pieces;
    void *blob;                    /* the whole file, owned               */
    void *aligned;                 /* aligned copy of the payload, owned  */
} mllm_model;

typedef struct {
    float *k, *v;                  /* n_layers x ctx x dim                */
    float *x, *h, *q, *y, *u, *att, *logits;
    int8_t *xq;
} mllm_state;

/* Returns 0 on success; on failure writes a message to err and returns -1. */
int mllm_load(mllm_model *m, const char *path, char *err, size_t errlen);
void mllm_free(mllm_model *m);

int mllm_state_init(mllm_state *s, const mllm_model *m);
void mllm_state_free(mllm_state *s);

/* Run token at position pos (0 <= pos < ctx). Returns the logits. */
const float *mllm_forward(const mllm_model *m, mllm_state *s, int token, int pos);

/* Encode bytes into token ids. Returns the count (at most max). */
int mllm_encode(const mllm_model *m, const unsigned char *text, size_t len,
                int *out, int max);
/* The bytes of one token (empty for <eos>). */
const unsigned char *mllm_piece(const mllm_model *m, int id, int *len);

/* temp <= 0: greedy argmax. Otherwise temperature sampling with xorshift32. */
int mllm_sample(const float *logits, int n, float temp, uint32_t *rng,
                float *scratch);

#endif

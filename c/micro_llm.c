/* micro-llm — runtime implementation.
 *
 * Bit-exactness rules (shared with microllm/reference.py):
 *   - dot products sum left to right, starting from the first product
 *   - exp is exp_f32 below, never libm's expf
 *   - constants are written as (float)<double literal>, like NumPy's F(x)
 *   - build with -ffp-contract=off (no FMA) and without -ffast-math
 */
#include "micro_llm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HEADER_SIZE 64
#define MAX_FILE (1u << 30)

/* ----------------------------------------------------------------------- */
/* little helpers                                                          */
/* ----------------------------------------------------------------------- */
static uint32_t rd32(const unsigned char *p)
{
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 |
           (uint32_t)p[3] << 24;
}

static uint32_t crc32(const unsigned char *p, size_t n)
{
    static uint32_t table[256];
    if (!table[1]) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
    }
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static float exp_f32(float x)
{
    if (x < (float)-87.0) x = (float)-87.0;
    if (x > (float)88.0) x = (float)88.0;
    float n = rintf(x * (float)1.44269504);
    float r = x - n * (float)0.693145751953125;
    r = r - n * (float)1.428606765330187e-06;
    float p = (float)(1.0 / 5040);
    p = p * r + (float)(1.0 / 720);
    p = p * r + (float)(1.0 / 120);
    p = p * r + (float)(1.0 / 24);
    p = p * r + (float)(1.0 / 6);
    p = p * r + (float)0.5;
    p = p * r + (float)1.0;
    p = p * r + (float)1.0;
    union { uint32_t u; float f; } b;
    b.u = (uint32_t)((int32_t)n + 127) << 23;
    return p * b.f;
}

/* ----------------------------------------------------------------------- */
/* loading                                                                 */
/* ----------------------------------------------------------------------- */
typedef struct {
    const unsigned char *src;
    size_t off;
    unsigned char *dst;
    size_t doff;
} cursor;

static const void *take(cursor *c, size_t nbytes)
{
    c->doff = (c->doff + 3) & ~(size_t)3;   /* keep float arrays aligned */
    void *p = c->dst + c->doff;
    memcpy(p, c->src + c->off, nbytes);
    c->off += nbytes;
    c->doff += nbytes;
    return p;
}

static void take_matrix(cursor *c, mllm_matrix *w, int rows, int cols, int int8)
{
    size_t n = (size_t)rows * (size_t)cols;
    w->rows = rows;
    w->cols = cols;
    w->f = NULL;
    w->q = NULL;
    w->s = NULL;
    if (int8) {
        w->q = take(c, n);
        w->s = take(c, (size_t)rows * 4);
    } else {
        w->f = take(c, n * 4);
    }
}

static uint64_t matrix_bytes(uint64_t r, uint64_t c, int int8)
{
    return int8 ? r * c + 4 * r : 4 * r * c;
}

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

#define FAIL(...) do { snprintf(err, errlen, __VA_ARGS__); goto fail; } while (0)

int mllm_load(mllm_model *m, const char *path, char *err, size_t errlen)
{
    memset(m, 0, sizeof *m);
    unsigned char *buf = NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) FAIL("cannot open %s", path);
    size_t cap = 1 << 16, size = 0;
    buf = malloc(cap);
    for (;;) {
        if (!buf) { fclose(fp); FAIL("out of memory"); }
        size_t got = fread(buf + size, 1, cap - size, fp);
        size += got;
        if (got == 0) break;
        if (size == cap) {
            if (cap >= MAX_FILE) { fclose(fp); FAIL("file too large"); }
            unsigned char *nb = realloc(buf, cap * 2);
            if (!nb) free(buf);
            buf = nb;
            cap *= 2;
        }
    }
    fclose(fp);
    m->blob = buf;

    if (size < HEADER_SIZE) FAIL("file too short for header (%zu bytes)", size);
    if (memcmp(buf, "MLLM", 4) != 0) FAIL("bad magic: not a micro-llm model");
    uint32_t h[11];
    for (int i = 0; i < 11; ++i) h[i] = rd32(buf + 4 + 4 * i);
    if (h[0] != 1) FAIL("unsupported version %u", h[0]);
    if (h[1] > 1) FAIL("bad dtype %u", h[1]);
    uint32_t V = h[2], D = h[3], L = h[4], NH = h[5], H = h[6], C = h[7];
    uint32_t NM = h[8], psize = h[9], pcrc = h[10];
    if (V < 258 || V > 65536 || D < 1 || D > 4096 || L < 1 || L > 64 ||
        NH < 1 || D % NH != 0 || H < 1 || H > 16384 || C < 1 || C > 4096)
        FAIL("bad dimensions (vocab %u dim %u layers %u heads %u hidden %u ctx %u)",
             V, D, L, NH, H, C);
    if (NM != V - 257) FAIL("merge count %u does not match vocab %u", NM, V);

    int q8 = (int)h[1];
    uint64_t need = 4ull * NM + matrix_bytes(V, D, q8) + 4ull * C * D + 4ull * D;
    need += (uint64_t)L * (8ull * D + 4 * matrix_bytes(D, D, q8) +
                           matrix_bytes(H, D, q8) + matrix_bytes(D, H, q8));
    if (psize != need) FAIL("payload size %u, expected %llu", psize,
                            (unsigned long long)need);
    if (size - HEADER_SIZE != psize)
        FAIL("file is %zu bytes, expected %llu (truncated or padded)", size,
             (unsigned long long)need + HEADER_SIZE);
    if (crc32(buf + HEADER_SIZE, psize) != pcrc) FAIL("checksum mismatch: file is corrupt");

    m->vocab = (int)V; m->dim = (int)D; m->n_layers = (int)L; m->n_heads = (int)NH;
    m->hidden = (int)H; m->ctx = (int)C; m->int8 = q8; m->eos = (int)V - 1;
    m->n_merges = (int)NM;

    /* one aligned copy of the payload; 4 bytes of slack per tensor
     * (5 global tensors + 14 per layer, counting int8 data and scales) */
    size_t slack = 4 * (size_t)(5 + 14 * L);
    m->aligned = malloc(psize + slack);
    m->layers = calloc(L, sizeof *m->layers);
    if (!m->aligned || !m->layers) FAIL("out of memory");
    cursor c = { buf + HEADER_SIZE, 0, m->aligned, 0 };
    m->merges = take(&c, 4 * (size_t)NM);
    take_matrix(&c, &m->tok, (int)V, (int)D, q8);
    m->pos = take(&c, 4 * (size_t)C * D);
    for (uint32_t l = 0; l < L; ++l) {
        mllm_layer *ly = &m->layers[l];
        ly->n1 = take(&c, 4 * (size_t)D);
        take_matrix(&c, &ly->wq, (int)D, (int)D, q8);
        take_matrix(&c, &ly->wk, (int)D, (int)D, q8);
        take_matrix(&c, &ly->wv, (int)D, (int)D, q8);
        take_matrix(&c, &ly->wo, (int)D, (int)D, q8);
        ly->n2 = take(&c, 4 * (size_t)D);
        take_matrix(&c, &ly->w1, (int)H, (int)D, q8);
        take_matrix(&c, &ly->w2, (int)D, (int)H, q8);
    }
    m->nf = take(&c, 4 * (size_t)D);

    /* tokenizer: piece table and a sorted (pair -> rank) index */
    m->piece_off = malloc(V * sizeof(uint32_t));
    m->piece_len = malloc(V * sizeof(uint32_t));
    m->rank = malloc(NM * 2 * sizeof(int32_t));
    if (!m->piece_off || !m->piece_len || !m->rank) FAIL("out of memory");
    uint64_t total = 256;
    for (uint32_t i = 0; i < NM; ++i) {
        uint32_t a = m->merges[2 * i], b = m->merges[2 * i + 1];
        if (a >= 256 + i || b >= 256 + i) FAIL("merge %u refers to a later token", i);
    }
    for (uint32_t i = 0; i < 256; ++i) m->piece_len[i] = 1;
    for (uint32_t i = 0; i < NM; ++i) {
        uint64_t len = (uint64_t)m->piece_len[m->merges[2 * i]] +
                       m->piece_len[m->merges[2 * i + 1]];
        total += len;
        if (total > (1u << 24)) FAIL("tokenizer pieces too long");
        m->piece_len[256 + i] = (uint32_t)len;
    }
    m->piece_len[V - 1] = 0;
    m->pieces = malloc(total ? total : 1);
    if (!m->pieces) FAIL("out of memory");
    uint32_t off = 0;
    for (uint32_t i = 0; i < 256; ++i) {
        m->piece_off[i] = off;
        m->pieces[off++] = (unsigned char)i;
    }
    for (uint32_t i = 0; i < NM; ++i) {
        uint32_t a = m->merges[2 * i], b = m->merges[2 * i + 1];
        m->piece_off[256 + i] = off;
        memcpy(m->pieces + off, m->pieces + m->piece_off[a], m->piece_len[a]);
        off += m->piece_len[a];
        memcpy(m->pieces + off, m->pieces + m->piece_off[b], m->piece_len[b]);
        off += m->piece_len[b];
    }
    m->piece_off[V - 1] = off;
    /* rank[] holds (key, rank) pairs sorted by key = left << 16 | right */
    for (uint32_t i = 0; i < NM; ++i) {
        m->rank[2 * i] = (int32_t)((uint32_t)m->merges[2 * i] << 16 | m->merges[2 * i + 1]);
        m->rank[2 * i + 1] = (int32_t)i;
    }
    qsort(m->rank, NM, 2 * sizeof(int32_t), cmp_u32);
    return 0;

fail:
    mllm_free(m);
    return -1;
}

void mllm_free(mllm_model *m)
{
    free(m->blob);
    free(m->aligned);
    free(m->layers);
    free(m->piece_off);
    free(m->piece_len);
    free(m->pieces);
    free(m->rank);
    memset(m, 0, sizeof *m);
}

int mllm_state_init(mllm_state *s, const mllm_model *m)
{
    size_t kv = (size_t)m->n_layers * m->ctx * m->dim;
    int big = m->hidden > m->dim ? m->hidden : m->dim;
    if (m->vocab > big) big = m->vocab;
    s->k = calloc(kv, sizeof(float));
    s->v = calloc(kv, sizeof(float));
    s->x = calloc(m->dim, sizeof(float));
    s->h = calloc(m->dim, sizeof(float));
    s->q = calloc(m->dim, sizeof(float));
    s->y = calloc(m->dim, sizeof(float));
    s->u = calloc(m->hidden, sizeof(float));
    s->att = calloc(m->ctx, sizeof(float));
    s->logits = calloc(m->vocab, sizeof(float));
    s->xq = calloc(big, 1);
    if (!s->k || !s->v || !s->x || !s->h || !s->q || !s->y || !s->u ||
        !s->att || !s->logits || !s->xq) {
        mllm_state_free(s);
        return -1;
    }
    return 0;
}

void mllm_state_free(mllm_state *s)
{
    free(s->k); free(s->v); free(s->x); free(s->h); free(s->q);
    free(s->y); free(s->u); free(s->att); free(s->logits); free(s->xq);
    memset(s, 0, sizeof *s);
}

/* ----------------------------------------------------------------------- */
/* forward pass                                                            */
/* ----------------------------------------------------------------------- */
static void matvec(float *out, const mllm_matrix *w, const float *x, int8_t *xq)
{
    int rows = w->rows, cols = w->cols;
    if (w->f) {
        for (int o = 0; o < rows; ++o) {
            const float *r = w->f + (size_t)o * cols;
            float acc = r[0] * x[0];
            for (int i = 1; i < cols; ++i) acc += r[i] * x[i];
            out[o] = acc;
        }
        return;
    }
    /* dynamic symmetric int8 quantisation of the input vector */
    float amax = 0.0f;
    for (int i = 0; i < cols; ++i) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    float sx = amax > 0.0f ? amax / (float)127 : (float)1;
    for (int i = 0; i < cols; ++i) {
        float qv = rintf(x[i] / sx);
        if (qv > 127.0f) qv = 127.0f;
        if (qv < -127.0f) qv = -127.0f;
        xq[i] = (int8_t)qv;
    }
    for (int o = 0; o < rows; ++o) {
        const int8_t *r = w->q + (size_t)o * cols;
        int32_t acc = 0;
        for (int i = 0; i < cols; ++i) acc += (int32_t)r[i] * (int32_t)xq[i];
        out[o] = (float)acc * (sx * w->s[o]);
    }
}

static void rmsnorm(float *out, const float *x, const float *g, int n)
{
    float ss = x[0] * x[0];
    for (int i = 1; i < n; ++i) ss += x[i] * x[i];
    float r = (float)1.0 / sqrtf(ss / (float)n + (float)1e-5);
    for (int i = 0; i < n; ++i) out[i] = x[i] * r * g[i];
}

const float *mllm_forward(const mllm_model *m, mllm_state *s, int token, int pos)
{
    int D = m->dim, hd = D / m->n_heads;
    float scale = (float)1.0 / sqrtf((float)hd);
    float *x = s->x, *h = s->h;

    if (m->tok.f) {
        const float *e = m->tok.f + (size_t)token * D;
        for (int i = 0; i < D; ++i) x[i] = e[i] + m->pos[(size_t)pos * D + i];
    } else {
        const int8_t *e = m->tok.q + (size_t)token * D;
        float sc = m->tok.s[token];
        for (int i = 0; i < D; ++i)
            x[i] = (float)e[i] * sc + m->pos[(size_t)pos * D + i];
    }

    for (int l = 0; l < m->n_layers; ++l) {
        const mllm_layer *ly = &m->layers[l];
        float *kc = s->k + (size_t)l * m->ctx * D;
        float *vc = s->v + (size_t)l * m->ctx * D;
        rmsnorm(h, x, ly->n1, D);
        matvec(s->q, &ly->wq, h, s->xq);
        matvec(kc + (size_t)pos * D, &ly->wk, h, s->xq);
        matvec(vc + (size_t)pos * D, &ly->wv, h, s->xq);

        for (int hh = 0; hh < m->n_heads; ++hh) {
            const float *q = s->q + hh * hd;
            float *att = s->att;
            for (int t = 0; t <= pos; ++t) {
                const float *k = kc + (size_t)t * D + hh * hd;
                float a = k[0] * q[0];
                for (int i = 1; i < hd; ++i) a += k[i] * q[i];
                att[t] = a * scale;
            }
            float mx = att[0];
            for (int t = 1; t <= pos; ++t) if (att[t] > mx) mx = att[t];
            float sum = 0.0f;
            for (int t = 0; t <= pos; ++t) {
                att[t] = exp_f32(att[t] - mx);
                sum = t ? sum + att[t] : att[t];
            }
            for (int t = 0; t <= pos; ++t) att[t] = att[t] / sum;
            float *y = s->y + hh * hd;
            for (int i = 0; i < hd; ++i) {
                float acc = att[0] * vc[hh * hd + i];
                for (int t = 1; t <= pos; ++t) acc += att[t] * vc[(size_t)t * D + hh * hd + i];
                y[i] = acc;
            }
        }
        matvec(h, &ly->wo, s->y, s->xq);
        for (int i = 0; i < D; ++i) x[i] = x[i] + h[i];

        rmsnorm(h, x, ly->n2, D);
        matvec(s->u, &ly->w1, h, s->xq);
        for (int i = 0; i < m->hidden; ++i) s->u[i] = s->u[i] > 0.0f ? s->u[i] : 0.0f;
        matvec(h, &ly->w2, s->u, s->xq);
        for (int i = 0; i < D; ++i) x[i] = x[i] + h[i];
    }
    rmsnorm(h, x, m->nf, D);
    matvec(s->logits, &m->tok, h, s->xq);
    return s->logits;
}

/* ----------------------------------------------------------------------- */
/* tokenizer                                                               */
/* ----------------------------------------------------------------------- */
static int is_alpha(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
static int is_digit(int c) { return c >= '0' && c <= '9'; }

static int merge_rank(const mllm_model *m, int a, int b)
{
    uint32_t key = (uint32_t)a << 16 | (uint32_t)b;
    int lo = 0, hi = m->n_merges - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        uint32_t k = (uint32_t)m->rank[2 * mid];
        if (k == key) return m->rank[2 * mid + 1];
        if (k < key) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

int mllm_encode(const mllm_model *m, const unsigned char *text, size_t len,
                int *out, int max)
{
    int n = 0;
    size_t i = 0;
    int *ids = malloc((len ? len : 1) * sizeof(int));
    if (!ids) return 0;
    while (i < len) {
        size_t start = i;
        int c = text[i];
        int (*cls)(int) = NULL;
        if (c == ' ' && i + 1 < len && is_alpha(text[i + 1])) { cls = is_alpha; i++; }
        else if (c == ' ' && i + 1 < len && is_digit(text[i + 1])) { cls = is_digit; i++; }
        else if (is_alpha(c)) cls = is_alpha;
        else if (is_digit(c)) cls = is_digit;
        if (cls) { while (i < len && cls(text[i])) i++; }
        else i++;

        int k = 0;
        for (size_t j = start; j < i; ++j) ids[k++] = text[j];
        for (;;) {
            int best = -1, at = -1;
            for (int j = 0; j + 1 < k; ++j) {
                int r = merge_rank(m, ids[j], ids[j + 1]);
                if (r >= 0 && (best < 0 || r < best)) { best = r; at = j; }
            }
            if (best < 0) break;
            ids[at] = 256 + best;
            memmove(ids + at + 1, ids + at + 2, (size_t)(k - at - 2) * sizeof(int));
            k--;
        }
        for (int j = 0; j < k && n < max; ++j) out[n++] = ids[j];
    }
    free(ids);
    return n;
}

const unsigned char *mllm_piece(const mllm_model *m, int id, int *len)
{
    *len = (int)m->piece_len[id];
    return m->pieces + m->piece_off[id];
}

/* ----------------------------------------------------------------------- */
/* sampling                                                                */
/* ----------------------------------------------------------------------- */
static float rng_f32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return (float)(x >> 8) * (float)(1.0 / 16777216.0);
}

int mllm_sample(const float *logits, int n, float temp, uint32_t *rng, float *cdf)
{
    if (temp <= 0.0f) {
        int best = 0;
        for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
        return best;
    }
    float mx = logits[0] / temp;
    for (int i = 1; i < n; ++i) {
        float l = logits[i] / temp;
        if (l > mx) mx = l;
    }
    float c = 0.0f;
    for (int i = 0; i < n; ++i) {
        float e = exp_f32(logits[i] / temp - mx);
        c = i ? c + e : e;
        cdf[i] = c;
    }
    float r = rng_f32(rng) * c;
    for (int i = 0; i < n; ++i) if (r < cdf[i]) return i;
    return n - 1;
}

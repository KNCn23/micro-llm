/* micro_llm — command-line front end.
 *
 *   micro_llm generate MODEL [-p TEXT | -f FILE] [-n N] [-t TEMP] [-s SEED]
 *                            [--no-cache] [--ids] [--logits FILE]
 *   micro_llm encode   MODEL FILE         token ids of a file's bytes
 *   micro_llm decode   MODEL ID...        bytes of token ids
 *   micro_llm ppl      MODEL TOKENS.u16 [--max-tokens N]
 *   micro_llm info     MODEL
 */
#include "micro_llm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static int usage(void)
{
    fprintf(stderr,
        "usage:\n"
        "  micro_llm generate MODEL [-p TEXT | -f FILE] [-n N] [-t TEMP] [-s SEED]\n"
        "                           [--no-cache] [--ids] [--logits FILE]\n"
        "  micro_llm encode   MODEL FILE\n"
        "  micro_llm decode   MODEL ID...\n"
        "  micro_llm ppl      MODEL TOKENS.u16 [--max-tokens N]\n"
        "  micro_llm info     MODEL\n");
    return 1;
}

static unsigned char *read_file(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    size_t cap = 4096, n = 0;
    unsigned char *buf = malloc(cap);
    size_t got;
    while (buf && (got = fread(buf + n, 1, cap - n, f)) > 0) {
        n += got;
        if (n == cap) {
            unsigned char *nb = realloc(buf, cap *= 2);
            if (!nb) free(buf);
            buf = nb;
        }
    }
    fclose(f);
    *len = n;
    return buf;
}

static double now(void) { return (double)clock() / CLOCKS_PER_SEC; }

static int load(mllm_model *m, mllm_state *s, const char *path)
{
    char err[256];
    if (mllm_load(m, path, err, sizeof err) != 0) {
        fprintf(stderr, "error: %s\n", err);
        return 2;
    }
    if (s && mllm_state_init(s, m) != 0) {
        fprintf(stderr, "error: out of memory\n");
        mllm_free(m);
        return 2;
    }
    return 0;
}

/* ----------------------------------------------------------------------- */
static int cmd_generate(int argc, char **argv)
{
    const char *prompt = "", *pfile = NULL, *logits_path = NULL;
    int n = 200, cache = 1, ids = 0;
    float temp = 0.8f;
    uint32_t seed = 42;
    for (int i = 3; i < argc; ++i) {
        const char *a = argv[i];
        int more = i + 1 < argc;
        if (!strcmp(a, "-p") && more) prompt = argv[++i];
        else if (!strcmp(a, "-f") && more) pfile = argv[++i];
        else if (!strcmp(a, "-n") && more) n = atoi(argv[++i]);
        else if (!strcmp(a, "-t") && more) temp = (float)atof(argv[++i]);
        else if (!strcmp(a, "-s") && more) seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(a, "--logits") && more) logits_path = argv[++i];
        else if (!strcmp(a, "--no-cache")) cache = 0;
        else if (!strcmp(a, "--ids")) ids = 1;
        else return usage();
    }
    mllm_model m;
    mllm_state s;
    if (load(&m, &s, argv[2])) return 2;

    unsigned char *text = (unsigned char *)prompt;
    size_t len = strlen(prompt);
    if (pfile && !(text = read_file(pfile, &len))) {
        fprintf(stderr, "error: cannot read %s\n", pfile);
        return 2;
    }
    int *seq = malloc((size_t)m.ctx * sizeof(int));
    float *cdf = malloc((size_t)m.vocab * sizeof(float));
    FILE *lf = logits_path ? fopen(logits_path, "wb") : NULL;
    if (!seq || !cdf || (logits_path && !lf)) {
        fprintf(stderr, "error: cannot allocate or open output\n");
        return 2;
    }
    seq[0] = m.eos;
    int np = 1 + mllm_encode(&m, text, len, seq + 1, m.ctx - 1);
    if (!ids) fwrite(text, 1, len, stdout);

    /* run(pos): logits for seq[pos] at position pos. Without the cache the
     * whole sequence 0..pos is recomputed from scratch every time. */
    double t0 = now();
    int produced = 0, steps = 0;
    for (int pos = 0; pos < m.ctx; ++pos) {
        if (pos >= np - 1 && produced >= n) break;
        const float *lg;
        if (cache) {
            lg = mllm_forward(&m, &s, seq[pos], pos);
        } else {
            for (int p = 0; p < pos; ++p) mllm_forward(&m, &s, seq[p], p);
            lg = mllm_forward(&m, &s, seq[pos], pos);
        }
        steps++;
        if (lf) fwrite(lg, sizeof(float), (size_t)m.vocab, lf);
        if (pos < np - 1) continue;                 /* still in the prompt */
        int next = mllm_sample(lg, m.vocab, temp, &seed, cdf);
        if (next == m.eos) break;
        produced++;
        if (ids) {
            printf("%d\n", next);
        } else {
            int plen;
            const unsigned char *pc = mllm_piece(&m, next, &plen);
            fwrite(pc, 1, (size_t)plen, stdout);
            fflush(stdout);
        }
        if (pos + 1 < m.ctx) seq[pos + 1] = next;
    }
    double dt = now() - t0;
    if (!ids) putchar('\n');
    fflush(stdout);
    fprintf(stderr, "[%s, %d prompt tokens, %d generated, %d forward passes, %.0f tok/s]\n",
            m.int8 ? "int8" : "fp32", np, produced, steps, dt > 0 ? steps / dt : 0.0);
    if (lf) fclose(lf);
    if (text != (unsigned char *)prompt) free(text);
    free(seq);
    free(cdf);
    mllm_state_free(&s);
    mllm_free(&m);
    return 0;
}

static int cmd_encode(int argc, char **argv)
{
    if (argc != 4) return usage();
    mllm_model m;
    if (load(&m, NULL, argv[2])) return 2;
    size_t len;
    unsigned char *text = read_file(argv[3], &len);
    if (!text) { fprintf(stderr, "error: cannot read %s\n", argv[3]); return 2; }
    int *ids = malloc((len + 1) * sizeof(int));
    int n = mllm_encode(&m, text, len, ids, (int)len + 1);
    for (int i = 0; i < n; ++i) printf(i ? " %d" : "%d", ids[i]);
    printf("\n");
    free(ids);
    free(text);
    mllm_free(&m);
    return 0;
}

static int cmd_decode(int argc, char **argv)
{
    mllm_model m;
    if (load(&m, NULL, argv[2])) return 2;
    for (int i = 3; i < argc; ++i) {
        int id = atoi(argv[i]), len;
        if (id < 0 || id >= m.vocab) {
            fprintf(stderr, "error: token id %d out of range\n", id);
            mllm_free(&m);
            return 2;
        }
        const unsigned char *p = mllm_piece(&m, id, &len);
        fwrite(p, 1, (size_t)len, stdout);
    }
    mllm_free(&m);
    return 0;
}

/* Perplexity over a stream of uint16 token ids, in non-overlapping windows
 * of ctx tokens (each window predicts tokens 1..ctx from its own prefix). */
static int cmd_ppl(int argc, char **argv)
{
    if (argc < 4) return usage();
    long max_tokens = -1;
    for (int i = 4; i + 1 < argc; i += 2)
        if (!strcmp(argv[i], "--max-tokens")) max_tokens = atol(argv[i + 1]);
    mllm_model m;
    mllm_state s;
    if (load(&m, &s, argv[2])) return 2;
    size_t bytes;
    unsigned char *raw = read_file(argv[3], &bytes);
    if (!raw) { fprintf(stderr, "error: cannot read %s\n", argv[3]); return 2; }
    size_t n = bytes / 2;
    double nll = 0.0, t0 = now();
    long count = 0, correct = 0;
    for (size_t w = 0; w + 1 < n; w += (size_t)m.ctx) {
        for (int p = 0; p < m.ctx && w + p + 1 < n; ++p) {
            int tok = raw[2 * (w + p)] | raw[2 * (w + p) + 1] << 8;
            int tgt = raw[2 * (w + p + 1)] | raw[2 * (w + p + 1) + 1] << 8;
            if (tok >= m.vocab || tgt >= m.vocab) {
                fprintf(stderr, "error: token id out of range in %s\n", argv[3]);
                return 2;
            }
            const float *lg = mllm_forward(&m, &s, tok, p);
            int best = 0;
            double mx = lg[0], z = 0.0;
            for (int i = 1; i < m.vocab; ++i) {
                if (lg[i] > mx) mx = lg[i];
                if (lg[i] > lg[best]) best = i;
            }
            for (int i = 0; i < m.vocab; ++i) z += exp(lg[i] - mx);
            nll += log(z) + mx - lg[tgt];
            correct += best == tgt;
            if (++count == max_tokens) goto done;
        }
    }
done:;
    double dt = now() - t0;
    printf("tokens %ld  nll %.4f  ppl %.3f  top1 %.4f  tok/s %.0f\n", count,
           nll / count, exp(nll / count), (double)correct / count,
           dt > 0 ? count / dt : 0.0);
    free(raw);
    mllm_state_free(&s);
    mllm_free(&m);
    return 0;
}

static int cmd_info(int argc, char **argv)
{
    if (argc != 3) return usage();
    mllm_model m;
    if (load(&m, NULL, argv[2])) return 2;
    printf("dtype %s  vocab %d  dim %d  layers %d  heads %d  hidden %d  ctx %d\n",
           m.int8 ? "int8" : "fp32", m.vocab, m.dim, m.n_layers, m.n_heads,
           m.hidden, m.ctx);
    mllm_free(&m);
    return 0;
}

int main(int argc, char **argv)
{
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    if (argc < 3) return usage();
    if (!strcmp(argv[1], "generate")) return cmd_generate(argc, argv);
    if (!strcmp(argv[1], "encode")) return cmd_encode(argc, argv);
    if (!strcmp(argv[1], "decode")) return cmd_decode(argc, argv);
    if (!strcmp(argv[1], "ppl")) return cmd_ppl(argc, argv);
    if (!strcmp(argv[1], "info")) return cmd_info(argc, argv);
    return usage();
}

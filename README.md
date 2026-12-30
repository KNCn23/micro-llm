# micro-llm

A small transformer language model, **trained from scratch in NumPy** and run
by a **dependency-free C99 runtime** in float32 or INT8. The C output is
**bit-for-bit identical** to an independent NumPy reference: every logit, at
every step, in both precisions.

It is the follow-up to [micro-cnn](https://github.com/KNCn23/micro-cnn) (an
INT8 CNN with a bit-exact C runtime), taken from images to text generation.

```
$ make -C c
$ ./c/micro_llm generate models/model_int8.mllm -p "Once upon a time" -n 120 -s 1
Once upon a time, in a big garden, there was a little girl named Mia. She loved
to explore and look at what wrong. One day, Mia's mom said it was okay. Mia was
very selfish and wanted to look for her mom's job. ...
[int8, 5 prompt tokens, 120 generated, 124 forward passes, 13778 tok/s]
```

The model has 935k parameters, so the stories are simple and sometimes odd, but
the grammar holds up.

## FP32 vs INT8 (measured)

From `python scripts/benchmark.py`; every number below comes from the C runtime
(full output in [results/benchmark.md](results/benchmark.md)):

| | FP32 | INT8 |
|---|---:|---:|
| Model file | 3,743,292 B | 1,013,308 B (3.69x smaller) |
| Speed (forward passes/s, 1 thread) | 3,331 | 11,306 (3.39x) |
| Held-out perplexity | 6.539 | 6.545 (+0.09%) |
| Held-out next-token top-1 | 55.31% | 55.27% |

- Held-out set: the last 5% of stories (1,345 stories, 343,564 tokens), never
  trained on. The NumPy float model scores 6.538 on the same windows.
- Greedy decoding from 50 held-out story openings: INT8 gives exactly the FP32
  text for 11 of 50 prompts, and the first 25.9 of 40 tokens agree on average.
  A tiny logit difference flips one argmax and the two stories then go their
  own way; the perplexity shows the quality is the same.
- Speed: Intel Core Ultra 5 245KF, `zig cc` 0.17.1 (clang) `-O2`, Windows,
  median of 3 runs. A likely reason INT8 is faster (not profiled): the compiler
  may vectorise integer dot products, while the float ones must stay
  sequential to stay bit-exact (see below).

## How it works

```
TinyStories ──▶ BPE tokenizer ──▶ NumPy transformer ──▶ export .mllm ──▶ C runtime
 (22.5 MB)      1024 tokens,       forward + backward,   fp32 or int8      KV cache,
                trained here       AdamW, 6000 steps                      sampling
                                                               │
                         NumPy reference ◀── bit-exact ────────┘
```

**Model.** GPT-style decoder: 4 layers, dim 128, 4 heads, MLP 512 with ReLU,
RMSNorm, learned positions, tied embedding, context 128 tokens. The backward
pass is written by hand and checked against finite differences. Training took
95 minutes on the CPU (6000 steps of 32 x 128 tokens, about 3.8 epochs); the
log is in [models/train.log](models/train.log).

**Tokenizer.** Byte-level BPE trained on the training split: 256 bytes, 767
merges and an `<eos>` token that separates stories and starts every prompt.
Text is split into chunks (`' '?[A-Za-z]+`, `' '?[0-9]+` or any single byte)
and merges never cross a chunk. About 3.1 characters per token.

**INT8.** Weights are symmetric per-row int8 (`w ≈ q · scale[row]`). Before each
matrix-vector product the input vector is quantised to int8 with one dynamic
scale, the product is accumulated in int32, then scaled back to float. Norms,
softmax, residuals and the KV cache stay float32. This differs from micro-cnn's
fully integer pipeline on purpose: transformer activations have outliers that a
fixed per-tensor scale handles badly, and dynamic per-vector scales are the
usual fix.

## Why it's bit-exact

Integer maths agrees by itself; float maths only agrees when both sides do the
same IEEE operations in the same order. The runtime and
[microllm/reference.py](microllm/reference.py) follow the same rules:

- every dot product is summed left to right, starting from the first product
  (`np.cumsum` accumulates sequentially, so NumPy can do it without loops);
- `exp` is our own degree-7 polynomial (max relative error 1e-7), not libm;
- everything else is a correctly rounded operation (`+ - * / sqrt rint`);
- the C code is compiled with `-ffp-contract=off`, so there are no fused
  multiply-adds; never build it with `-ffast-math`.

The tests compare raw float bits, not values within a tolerance.

## Tests

```bash
pip install -r requirements.txt
CC=cc pytest -q          # builds c/ with $CC; on Windows e.g. CC="zig cc"
```

- **C vs reference:** FP32 and INT8, greedy and sampled (seeded xorshift32),
  three prompts including an empty one, prompts longer than the context and
  generation up to the context end. All logits must be bit-identical.
- **KV cache:** `--no-cache` recomputes the whole sequence at every step and
  must give the same bits as the cached run.
- **Tokenizer:** the training tokenizer, the reference and C produce the same
  ids for ASCII, Unicode, all 256 byte values and whitespace edge cases;
  decoding gives back the exact bytes.
- **Damaged model files:** truncation, extra bytes, bad magic, version or
  dtype, impossible dimensions, a flipped weight byte (CRC-32), and merges
  that point forward. C must exit with code 2 and an `error:` message, and the
  reference must refuse them too.
- **Training:** the hand-written backward pass against finite differences.

CI runs all of it with gcc and clang.

## Reproduce

```bash
python scripts/prepare.py     # download data, train tokenizer, tokenise
python scripts/train.py       # ~95 min on a desktop CPU  -> models/model.npz
python scripts/export.py      # -> models/model_fp32.mllm, models/model_int8.mllm
python scripts/benchmark.py   # -> results/benchmark.md
```

The trained model files are committed, so `make -C c && pytest` works right
after cloning; only `prepare.py` and `benchmark.py` need the dataset.

## Command line

```
micro_llm generate MODEL [-p TEXT | -f FILE] [-n N] [-t TEMP] [-s SEED]
                         [--no-cache] [--ids] [--logits FILE]
micro_llm encode   MODEL FILE            token ids of a file
micro_llm decode   MODEL ID...           text of token ids
micro_llm ppl      MODEL TOKENS.u16      perplexity over uint16 token ids
micro_llm info     MODEL
```

`-t 0` is greedy. The runtime needs only the C standard library and assumes a
little-endian CPU.

## Project layout

```
microllm/
  data.py        TinyStories download (pinned revision, sha256) and split
  tokenizer.py   byte-level BPE training and encoding
  model.py       the transformer: forward, backward, AdamW
  export.py      INT8 quantisation and the .mllm file format
  reference.py   independent bit-exact NumPy runtime
c/
  micro_llm.{c,h}  loader, tokenizer, forward pass, sampling
  main.c           command-line front end
scripts/         prepare · train · export · benchmark
models/          model_fp32.mllm, model_int8.mllm, train.log
tests/           pytest: C vs reference, tokenizer, KV cache, bad files
```

## Data and licences

- **Training data:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
  by Ronen Eldan and Yuanzhi Li ([paper](https://arxiv.org/abs/2305.07759)),
  file `TinyStoriesV2-GPT4-valid.txt` at revision `f54c09f`, licensed
  **CDLA-Sharing-1.0**. Only ASCII-only stories are used. The data is not in
  this repository; `scripts/prepare.py` downloads it and checks its sha256.
- **Model:** trained from scratch here; no pretrained weights are used.
- **Code and model files:** MIT, see [LICENSE](LICENSE).

## Limitations

- 935k parameters and a 128-token context: it writes short, simple stories, and
  generation stops when the context is full.
- English ASCII only; other bytes are tokenised but the model has never seen them.
- One thread, no SIMD intrinsics. The speeds above are for comparing FP32 with
  INT8, not a performance claim.

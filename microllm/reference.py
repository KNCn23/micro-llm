"""Bit-exact NumPy reference for the C runtime.

Self-contained on purpose: it reads the .mllm file itself and does not
import the training code, so it is an independent second implementation.

Floating point only agrees bit-for-bit when both sides perform the same
float32 operations in the same order. The rules, mirrored in c/micro_llm.c:

  * every dot product is a left-to-right sum starting from the first
    product (np.cumsum is a sequential accumulation)
  * exp() is our own polynomial (exp_f32), not the platform's libm
  * only correctly rounded operations otherwise: + - * / sqrt rint
  * INT8 matmuls accumulate in exact integers
  * C is compiled with -ffp-contract=off so no fused multiply-adds
"""
from __future__ import annotations

import re
import struct
import zlib

import numpy as np

F = np.float32
HEADER = struct.Struct("<4s11I16x")
EPS = F(1e-5)


class FormatError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# float32 primitives
# --------------------------------------------------------------------------- #
def dot_rows(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    """out[o] = sum_i w[o, i] * x[i], summed left to right."""
    return np.cumsum(w * x[None, :], axis=1, dtype=F)[:, -1]


def exp_f32(x):
    """exp for x <= 88 using only + - * rint and an exponent bit trick."""
    x = np.clip(np.asarray(x, dtype=F), F(-87.0), F(88.0))
    n = np.rint(x * F(1.44269504))
    r = x - n * F(0.693145751953125)
    r = r - n * F(1.428606765330187e-06)
    p = F(1.0 / 5040)
    for c in (1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0):
        p = p * r + F(c)
    bits = ((n.astype(np.int32) + 127) << 23).astype(np.int32)
    return (p * bits.view(F)).astype(F)


def rmsnorm(x, g):
    ss = np.cumsum(x * x, dtype=F)[-1]
    r = F(1.0) / np.sqrt(ss / F(x.size) + EPS)
    return x * r * g


def quantize_act(x):
    amax = np.abs(x).max()
    s = amax / F(127) if amax > 0 else F(1)
    q = np.clip(np.rint(x / s), -127, 127).astype(np.int64)
    return q, F(s)


# --------------------------------------------------------------------------- #
# model file
# --------------------------------------------------------------------------- #
class Matrix:
    def __init__(self, rows, cols, f=None, q=None, s=None):
        self.rows, self.cols, self.f, self.q, self.s = rows, cols, f, q, s

    def row(self, i):
        if self.f is not None:
            return self.f[i]
        return self.q[i].astype(F) * self.s[i]

    def matvec(self, x):
        if self.f is not None:
            return dot_rows(self.f, x)
        xq, sx = quantize_act(x)
        acc = self.q @ xq                      # exact int64
        return acc.astype(F) * (sx * self.s)


class Model:
    def __init__(self, path):
        data = open(path, "rb").read()
        if len(data) < HEADER.size:
            raise FormatError("file too short for header")
        (magic, version, dtype, self.vocab, self.dim, self.n_layers,
         self.n_heads, self.hidden, self.ctx, n_merges, size, crc) = \
            HEADER.unpack_from(data)
        if magic != b"MLLM":
            raise FormatError("bad magic")
        if version != 1:
            raise FormatError("unsupported version")
        if dtype not in (0, 1):
            raise FormatError("bad dtype")
        if self.dim % self.n_heads or n_merges != self.vocab - 257:
            raise FormatError("inconsistent dimensions")
        body = data[HEADER.size:]
        if len(body) != size:
            raise FormatError("payload size mismatch")
        if zlib.crc32(body) != crc:
            raise FormatError("checksum mismatch")
        self.int8 = dtype == 1
        self._off = 0
        self._body = body

        merges = self._take("<u2", 2 * n_merges).reshape(-1, 2)
        self.merges = [(int(a), int(b)) for a, b in merges]
        if any(max(m) >= 256 + i for i, m in enumerate(self.merges)):
            raise FormatError("merge refers to a later token")
        D, H = self.dim, self.hidden
        self.tok = self._matrix(self.vocab, D)
        self.pos = self._take("<f4", self.ctx * D).reshape(self.ctx, D)
        self.layers = []
        for _ in range(self.n_layers):
            L = {"n1": self._take("<f4", D)}
            for k in ("wq", "wk", "wv", "wo"):
                L[k] = self._matrix(D, D)
            L["n2"] = self._take("<f4", D)
            L["w1"] = self._matrix(H, D)
            L["w2"] = self._matrix(D, H)
            self.layers.append(L)
        self.nf = self._take("<f4", D)
        if self._off != len(body):
            raise FormatError("payload size mismatch")
        self.tokenizer = Tokenizer(self.merges)
        self.eos = self.vocab - 1

    def _take(self, dt, n):
        nbytes = np.dtype(dt).itemsize * n
        if self._off + nbytes > len(self._body):
            raise FormatError("payload size mismatch")
        a = np.frombuffer(self._body, dt, n, self._off).astype(dt[1:])
        self._off += nbytes
        return a

    def _matrix(self, rows, cols):
        if not self.int8:
            return Matrix(rows, cols, f=self._take("<f4", rows * cols).reshape(rows, cols))
        q = self._take("<i1", rows * cols).reshape(rows, cols).astype(np.int64)
        return Matrix(rows, cols, q=q, s=self._take("<f4", rows))


# --------------------------------------------------------------------------- #
# tokenizer (same rules as microllm/tokenizer.py, written independently)
# --------------------------------------------------------------------------- #
_CHUNK = re.compile(rb" ?[A-Za-z]+| ?[0-9]+|[\x00-\xff]", re.DOTALL)


class Tokenizer:
    def __init__(self, merges):
        self.rank = {m: i for i, m in enumerate(merges)}
        self.piece = [bytes([i]) for i in range(256)]
        for a, b in merges:
            self.piece.append(self.piece[a] + self.piece[b])

    def encode(self, data: bytes) -> list[int]:
        out = []
        for chunk in _CHUNK.findall(data):
            ids = list(chunk)
            while True:
                ranks = [self.rank.get(p, 1 << 30) for p in zip(ids, ids[1:])]
                if not ranks or min(ranks) == 1 << 30:
                    break
                i = ranks.index(min(ranks))
                ids[i:i + 2] = [256 + ranks[i]]
            out.extend(ids)
        return out

    def decode(self, ids) -> bytes:
        return b"".join(self.piece[i] for i in ids if i < len(self.piece))


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #
class Session:
    """One generation: a KV cache plus the step function."""

    def __init__(self, m: Model):
        self.m = m
        self.k = [np.zeros((m.ctx, m.dim), F) for _ in range(m.n_layers)]
        self.v = [np.zeros((m.ctx, m.dim), F) for _ in range(m.n_layers)]

    def step(self, token: int, pos: int) -> np.ndarray:
        m = self.m
        hd = m.dim // m.n_heads
        scale = F(1.0) / np.sqrt(F(hd))
        x = m.tok.row(token) + m.pos[pos]
        for l, L in enumerate(m.layers):
            h = rmsnorm(x, L["n1"])
            q = L["wq"].matvec(h)
            self.k[l][pos] = L["wk"].matvec(h)
            self.v[l][pos] = L["wv"].matvec(h)
            y = np.empty(m.dim, F)
            for hh in range(m.n_heads):
                sl = slice(hh * hd, (hh + 1) * hd)
                K = self.k[l][:pos + 1, sl]
                V = self.v[l][:pos + 1, sl]
                s = dot_rows(K, q[sl]) * scale
                e = exp_f32(s - s.max())
                p = e / np.cumsum(e, dtype=F)[-1]
                y[sl] = np.cumsum(p[:, None] * V, axis=0, dtype=F)[-1]
            x = x + L["wo"].matvec(y)
            h2 = rmsnorm(x, L["n2"])
            u = L["w1"].matvec(h2)
            r = np.where(u > 0, u, F(0))
            x = x + L["w2"].matvec(r)
        return m.tok.matvec(rmsnorm(x, m.nf))


class Rng:
    """xorshift32, as in the C runtime."""

    def __init__(self, seed: int):
        self.s = (seed & 0xFFFFFFFF) or 1

    def next_f32(self):
        s = self.s
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        self.s = s
        return F(s >> 8) * F(1.0 / 16777216.0)


def sample(logits, temp: float, rng: Rng) -> int:
    if temp <= 0:
        return int(np.argmax(logits))
    l = logits / F(temp)
    cdf = np.cumsum(exp_f32(l - l.max()), dtype=F)
    r = rng.next_f32() * cdf[-1]
    hit = np.nonzero(r < cdf)[0]
    return int(hit[0]) if hit.size else len(cdf) - 1


def generate(m: Model, prompt: bytes, n: int, temp: float = 0.0, seed: int = 42):
    """Returns (generated token ids, list of logits vectors, one per step)."""
    toks = [m.eos] + m.tokenizer.encode(prompt)
    toks = toks[:m.ctx]
    sess, rng = Session(m), Rng(seed)
    out, all_logits = [], []
    pos = 0
    for pos, t in enumerate(toks[:-1]):
        all_logits.append(sess.step(t, pos))
    pos = len(toks) - 1
    cur = toks[-1]
    while len(out) < n and pos < m.ctx:
        logits = sess.step(cur, pos)
        all_logits.append(logits)
        nxt = sample(logits, temp, rng)
        if nxt == m.eos:
            break
        out.append(nxt)
        cur, pos = nxt, pos + 1
    return out, all_logits

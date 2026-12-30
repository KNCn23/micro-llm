"""INT8 weight quantisation and the .mllm model file writer.

File layout (all little-endian), read by c/micro_llm.c and reference.py:

  header, 64 bytes
    0  char[4]  magic "MLLM"
    4  u32      version (1)
    8  u32      dtype: 0 = float32 weights, 1 = int8 weights
   12  u32      vocab, dim, n_layers, n_heads, hidden, ctx   (6 x u32)
   36  u32      n_merges (= vocab - 257)
   40  u32      payload size in bytes
   44  u32      CRC-32 of the payload
   48  u8[16]   reserved, zero
  payload
    merges      n_merges x (u16 left, u16 right)
    tok         matrix (vocab x dim)     also the output layer (tied)
    pos         f32 (ctx x dim)
    per layer   n1 f32[dim], wq wk wv wo matrix (dim x dim),
                n2 f32[dim], w1 matrix (hidden x dim), w2 matrix (dim x hidden)
    nf          f32[dim]

A "matrix" is f32[rows*cols] for dtype 0, and for dtype 1 int8[rows*cols]
followed by f32[rows] per-row scales (w ~= q * scale[row]).
"""
from __future__ import annotations

import struct
import zlib

import numpy as np

from .model import Config

MAGIC = b"MLLM"
VERSION = 1
HEADER = struct.Struct("<4s11I16x")
assert HEADER.size == 64
MATRICES = ("wq", "wk", "wv", "wo", "w1", "w2")


def quantize_rows(w: np.ndarray):
    """Symmetric per-row int8: q = round(w / s), s = max|w_row| / 127."""
    w = w.astype(np.float32)
    amax = np.abs(w).max(axis=1)
    s = np.where(amax > 0, amax / np.float32(127), np.float32(1)).astype(np.float32)
    q = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s


def _matrix(w, int8: bool) -> bytes:
    if not int8:
        return np.ascontiguousarray(w, dtype="<f4").tobytes()
    q, s = quantize_rows(w)
    return q.tobytes() + s.astype("<f4").tobytes()


def _vec(v) -> bytes:
    return np.ascontiguousarray(v, dtype="<f4").tobytes()


def payload(p: dict, cfg: Config, merges, int8: bool) -> bytes:
    parts = [np.array(merges, dtype="<u2").tobytes(),
             _matrix(p["tok"], int8), _vec(p["pos"])]
    for l in range(cfg.n_layers):
        parts.append(_vec(p[f"{l}.n1"]))
        for k in ("wq", "wk", "wv", "wo"):
            parts.append(_matrix(p[f"{l}.{k}"], int8))
        parts.append(_vec(p[f"{l}.n2"]))
        parts.append(_matrix(p[f"{l}.w1"], int8))
        parts.append(_matrix(p[f"{l}.w2"], int8))
    parts.append(_vec(p["nf"]))
    return b"".join(parts)


def header(cfg: Config, n_merges: int, int8: bool, body: bytes) -> bytes:
    return HEADER.pack(MAGIC, VERSION, int(int8), cfg.vocab, cfg.dim,
                       cfg.n_layers, cfg.n_heads, cfg.hidden, cfg.ctx,
                       n_merges, len(body), zlib.crc32(body))


def write(path, p: dict, cfg: Config, merges, int8: bool) -> int:
    body = payload(p, cfg, merges, int8)
    data = header(cfg, len(merges), int8, body) + body
    with open(path, "wb") as f:
        f.write(data)
    return len(data)

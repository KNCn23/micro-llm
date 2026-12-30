"""A small GPT-style transformer in plain NumPy: forward, backward, AdamW.

  x   = tok_emb[ids] + pos_emb[t]
  per layer:
    x += Wo · attn(RMSNorm(x))          causal multi-head attention
    x += W2 · relu(W1 · RMSNorm(x))      MLP
  logits = tok_emb · RMSNorm(x)          (tied embedding)

No biases, RMSNorm with a learned gain, learned positional embeddings.
Matrices are stored (out, in), the layout the C runtime reads.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

EPS = 1e-5


@dataclass
class Config:
    vocab: int = 1024
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    hidden: int = 512
    ctx: int = 128


LAYER_KEYS = ("n1", "wq", "wk", "wv", "wo", "n2", "w1", "w2")


def init_params(cfg: Config, seed: int = 0, dtype=np.float32) -> dict:
    rng = np.random.default_rng(seed)
    std, rstd = 0.02, 0.02 / np.sqrt(2 * cfg.n_layers)
    D, H = cfg.dim, cfg.hidden

    def n(shape, s):
        return (rng.standard_normal(shape) * s).astype(dtype)

    p = {"tok": n((cfg.vocab, D), std), "pos": n((cfg.ctx, D), std),
         "nf": np.ones(D, dtype)}
    for l in range(cfg.n_layers):
        p[f"{l}.n1"] = np.ones(D, dtype)
        p[f"{l}.wq"] = n((D, D), std)
        p[f"{l}.wk"] = n((D, D), std)
        p[f"{l}.wv"] = n((D, D), std)
        p[f"{l}.wo"] = n((D, D), rstd)
        p[f"{l}.n2"] = np.ones(D, dtype)
        p[f"{l}.w1"] = n((H, D), std)
        p[f"{l}.w2"] = n((D, H), rstd)
    return p


def n_params(p: dict) -> int:
    return int(sum(v.size for v in p.values()))


# --------------------------------------------------------------------------- #
# building blocks
# --------------------------------------------------------------------------- #
def rms_fwd(x, g):
    r = 1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)
    return x * r * g, (x, r, g)


def rms_bwd(dy, cache):
    x, r, g = cache
    dg = (dy * x * r).reshape(-1, x.shape[-1]).sum(0)
    dxh = dy * g
    dx = r * dxh - (r ** 3) * x * (dxh * x).mean(-1, keepdims=True)
    return dx, dg


def forward(p: dict, cfg: Config, idx: np.ndarray, targets=None):
    """idx: (B, T) int. Returns logits (and loss + cache when targets given)."""
    B, T = idx.shape
    D, nh = cfg.dim, cfg.n_heads
    hd = D // nh
    scale = 1.0 / np.sqrt(hd)
    mask = np.triu(np.ones((T, T), dtype=bool), 1)

    x = p["tok"][idx] + p["pos"][:T]
    caches = []
    for l in range(cfg.n_layers):
        w = {k: p[f"{l}.{k}"] for k in LAYER_KEYS}
        h, c_n1 = rms_fwd(x, w["n1"])
        q = (h @ w["wq"].T).reshape(B, T, nh, hd).transpose(0, 2, 1, 3)
        k = (h @ w["wk"].T).reshape(B, T, nh, hd).transpose(0, 2, 1, 3)
        v = (h @ w["wv"].T).reshape(B, T, nh, hd).transpose(0, 2, 1, 3)
        s = (q @ k.transpose(0, 1, 3, 2)) * scale
        s[..., mask] = -np.inf
        s = s - s.max(-1, keepdims=True)
        a = np.exp(s)
        a /= a.sum(-1, keepdims=True)
        y = (a @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + y @ w["wo"].T
        h2, c_n2 = rms_fwd(x, w["n2"])
        u = h2 @ w["w1"].T
        r = np.maximum(u, 0)
        x = x + r @ w["w2"].T
        caches.append((h, c_n1, q, k, v, a, y, h2, c_n2, u, r))
    hf, c_nf = rms_fwd(x, p["nf"])
    logits = hf @ p["tok"].T
    if targets is None:
        return logits

    z = logits - logits.max(-1, keepdims=True)
    lse = np.log(np.exp(z).sum(-1, keepdims=True))
    logp = z - lse
    loss = -np.take_along_axis(logp, targets[..., None], -1).mean()
    return logits, float(loss), (idx, targets, logp, hf, c_nf, caches)


def backward(p: dict, cfg: Config, cache) -> dict:
    idx, targets, logp, hf, c_nf, caches = cache
    B, T = idx.shape
    D, nh = cfg.dim, cfg.n_heads
    hd = D // nh
    scale = 1.0 / np.sqrt(hd)
    N = B * T
    g = {}

    dlogits = np.exp(logp)
    np.put_along_axis(dlogits, targets[..., None],
                      np.take_along_axis(dlogits, targets[..., None], -1) - 1, -1)
    dlogits /= N
    g["tok"] = dlogits.reshape(N, -1).T @ hf.reshape(N, D)
    dhf = dlogits @ p["tok"]
    dx, g["nf"] = rms_bwd(dhf, c_nf)

    for l in reversed(range(cfg.n_layers)):
        w = {k: p[f"{l}.{k}"] for k in LAYER_KEYS}
        h, c_n1, q, k, v, a, y, h2, c_n2, u, r = caches[l]
        # MLP
        g[f"{l}.w2"] = dx.reshape(N, D).T @ r.reshape(N, -1)
        dr = dx @ w["w2"]
        du = dr * (u > 0)
        g[f"{l}.w1"] = du.reshape(N, -1).T @ h2.reshape(N, D)
        dh2 = du @ w["w1"]
        dxn, g[f"{l}.n2"] = rms_bwd(dh2, c_n2)
        dx = dx + dxn
        # attention
        g[f"{l}.wo"] = dx.reshape(N, D).T @ y.reshape(N, D)
        dy = (dx @ w["wo"]).reshape(B, T, nh, hd).transpose(0, 2, 1, 3)
        da = dy @ v.transpose(0, 1, 3, 2)
        dv = a.transpose(0, 1, 3, 2) @ dy
        ds = a * (da - (da * a).sum(-1, keepdims=True)) * scale
        dq = ds @ k
        dk = ds.transpose(0, 1, 3, 2) @ q

        def merge(t):
            return t.transpose(0, 2, 1, 3).reshape(N, D)

        dq, dk, dv = merge(dq), merge(dk), merge(dv)
        hN = h.reshape(N, D)
        g[f"{l}.wq"] = dq.T @ hN
        g[f"{l}.wk"] = dk.T @ hN
        g[f"{l}.wv"] = dv.T @ hN
        dh = (dq @ w["wq"] + dk @ w["wk"] + dv @ w["wv"]).reshape(B, T, D)
        dxn, g[f"{l}.n1"] = rms_bwd(dh, c_n1)
        dx = dx + dxn

    g["pos"] = np.zeros_like(p["pos"])
    g["pos"][:T] = dx.sum(0)
    np.add.at(g["tok"], idx.reshape(-1), dx.reshape(N, D))
    return g


# --------------------------------------------------------------------------- #
# optimiser
# --------------------------------------------------------------------------- #
class AdamW:
    def __init__(self, p, lr=1e-3, betas=(0.9, 0.95), wd=0.1, eps=1e-8):
        self.lr, self.b1, self.b2, self.wd, self.eps = lr, *betas, wd, eps
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0

    def step(self, p, g, lr):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for k in p:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g[k] * g[k]
            upd = (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)
            if p[k].ndim == 2:                      # no decay on norm gains
                upd = upd + self.wd * p[k]
            p[k] -= (lr * upd).astype(p[k].dtype)


def clip_grads(g, max_norm=1.0):
    norm = float(np.sqrt(sum(float((v * v).sum()) for v in g.values())))
    if norm > max_norm:
        for k in g:
            g[k] *= max_norm / norm
    return norm


def save(path, p, cfg: Config, merges):
    np.savez(path, **p, __config=np.array(list(asdict(cfg).values())),
             __merges=np.array(merges, dtype=np.int32))


def load(path):
    z = np.load(path)
    cfg = Config(*[int(v) for v in z["__config"]])
    p = {k: z[k] for k in z.files if not k.startswith("__")}
    merges = [tuple(int(x) for x in m) for m in z["__merges"]]
    return p, cfg, merges

"""The hand-written backward pass must match finite differences."""
import numpy as np

from microllm import model as M


def test_backward_matches_finite_differences():
    cfg = M.Config(vocab=11, dim=8, n_layers=2, n_heads=2, hidden=12, ctx=6)
    p = M.init_params(cfg, seed=1, dtype=np.float64)
    rng = np.random.default_rng(2)
    for k in p:                      # non-trivial norm gains
        if p[k].ndim == 1:
            p[k] = p[k] + 0.3 * rng.standard_normal(p[k].shape)
        else:
            p[k] = p[k] * 10
    idx = rng.integers(0, cfg.vocab, (2, 5))
    tgt = rng.integers(0, cfg.vocab, (2, 5))

    _, _, cache = M.forward(p, cfg, idx, tgt)
    g = M.backward(p, cfg, cache)

    for k, v in p.items():
        flat = v.reshape(-1)
        for i in rng.choice(flat.size, size=min(5, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + 1e-5
            lp = M.forward(p, cfg, idx, tgt)[1]
            flat[i] = old - 1e-5
            lm = M.forward(p, cfg, idx, tgt)[1]
            flat[i] = old
            num = (lp - lm) / 2e-5
            ana = g[k].reshape(-1)[i]
            assert abs(num - ana) <= 1e-6 + 1e-4 * abs(num), (k, i, num, ana)

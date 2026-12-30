"""The C runtime against the independent NumPy reference.

Every logit of every step must be bit-for-bit identical, in float32 and
int8, greedy and sampled, with the KV cache on and off.
"""
import numpy as np
import pytest

from conftest import MODELS, run
from microllm import reference as R

PROMPTS = [b"Once upon a time, there was a",
           b"Lily and Ben went to the park. They saw",
           b""]


@pytest.fixture(scope="module")
def ref():
    return {k: R.Model(p) for k, p in MODELS.items()}


def c_generate(exe, path, prompt, n, temp, seed, tmp_path, cache=True):
    pf = tmp_path / "prompt.txt"
    pf.write_bytes(prompt)
    lf = tmp_path / "logits.bin"
    args = ["generate", path, "-f", pf, "-n", n, "-t", temp, "-s", seed,
            "--ids", "--logits", lf]
    if not cache:
        args.append("--no-cache")
    out = run(exe, *args)
    ids = [int(x) for x in out.stdout.split()]
    return ids, np.fromfile(lf, dtype=np.float32)


@pytest.mark.parametrize("dtype", ["fp32", "int8"])
@pytest.mark.parametrize("temp", [0.0, 0.8])
@pytest.mark.parametrize("prompt", PROMPTS)
def test_bit_exact_against_reference(exe, ref, tmp_path, dtype, temp, prompt):
    m = ref[dtype]
    ids, logits = R.generate(m, prompt, 24, temp, seed=7)
    c_ids, c_logits = c_generate(exe, MODELS[dtype], prompt, 24, temp, 7, tmp_path)
    assert c_ids == ids
    expect = np.concatenate(logits)
    assert c_logits.shape == expect.shape
    assert np.array_equal(c_logits.view(np.int32), expect.view(np.int32))


@pytest.mark.parametrize("dtype", ["fp32", "int8"])
def test_kv_cache_on_and_off_identical(exe, tmp_path, dtype):
    on = c_generate(exe, MODELS[dtype], PROMPTS[0], 40, 0.8, 3, tmp_path, cache=True)
    off = c_generate(exe, MODELS[dtype], PROMPTS[0], 40, 0.8, 3, tmp_path, cache=False)
    assert on[0] == off[0]
    assert np.array_equal(on[1].view(np.int32), off[1].view(np.int32))


def test_generation_stops_at_context_end(exe, ref, tmp_path):
    m = ref["int8"]
    ids, logits = R.generate(m, PROMPTS[0], 10_000, 1.0, seed=11)
    c_ids, c_logits = c_generate(exe, MODELS["int8"], PROMPTS[0], 10_000, 1.0, 11, tmp_path)
    assert c_ids == ids
    assert np.array_equal(c_logits.view(np.int32), np.concatenate(logits).view(np.int32))
    assert c_logits.size <= m.ctx * m.vocab


def test_prompt_longer_than_context_is_truncated(exe, ref, tmp_path):
    long_prompt = b"The cat sat on the mat. " * 60          # > 128 tokens
    m = ref["fp32"]
    ids, logits = R.generate(m, long_prompt, 5, 0.0)
    c_ids, c_logits = c_generate(exe, MODELS["fp32"], long_prompt, 5, 0.0, 42, tmp_path)
    assert c_ids == ids
    assert len(ids) == 1                         # only the last position is left
    assert np.array_equal(c_logits.view(np.int32), np.concatenate(logits).view(np.int32))


def test_text_output_is_prompt_plus_continuation(exe):
    out = run(exe, "generate", MODELS["int8"], "-p", "Once upon a time", "-n", 20,
              "-t", 0).stdout
    assert out.startswith(b"Once upon a time")
    assert len(out) > len(b"Once upon a time") + 10

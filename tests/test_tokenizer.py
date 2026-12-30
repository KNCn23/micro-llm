"""Tokenizer: training-side Python, reference Python and C must agree."""
import pytest

from conftest import MODELS, run
from microllm import reference as R
from microllm.tokenizer import Tokenizer, chunks

CASES = [
    b"",
    b"a",
    b"Once upon a time, there was a little girl named Lily.",
    b"  two  spaces,\ttab and\nnew lines\r\n",
    b"Numbers 12345 and 3.14, 2024-12-30!",
    b"supercalifragilisticexpialidocious " * 3,
    b"CAPS and MiXeD case",
    "unicode: café, İstanbul, 日本, emoji \U0001f600".encode("utf-8"),
    bytes(range(256)),
    b"\x00\x01 a\x00b",
]


@pytest.fixture(scope="module")
def tokenizers():
    m = R.Model(MODELS["int8"])
    return m.tokenizer, Tokenizer(m.merges)


def test_chunk_rule():
    assert chunks(b"Hi there, 42 cats") == [b"Hi", b" there", b",", b" 42", b" cats"]
    assert chunks(b"a  b") == [b"a", b" ", b" b"]


def test_roundtrip_python(tokenizers):
    _, tok = tokenizers
    for text in CASES:
        assert tok.decode_bytes(tok.encode(text)) == text


@pytest.mark.parametrize("text", CASES)
def test_c_matches_python(exe, tokenizers, tmp_path, text):
    ref_tok, train_tok = tokenizers
    expect = train_tok.encode(text)
    assert ref_tok.encode(text) == expect
    f = tmp_path / "in.bin"
    f.write_bytes(text)
    got = [int(x) for x in run(exe, "encode", MODELS["int8"], f).stdout.split()]
    assert got == expect
    if expect:
        out = run(exe, "decode", MODELS["int8"], *expect).stdout
        assert out == text


def test_merges_compress_english(tokenizers):
    _, tok = tokenizers
    text = b"Once upon a time, there was a little girl named Lily. She liked to play."
    assert len(tok.encode(text)) < len(text) / 2.5


def test_decode_rejects_bad_id(exe):
    r = run(exe, "decode", MODELS["int8"], 5000, check=False)
    assert r.returncode == 2 and b"out of range" in r.stderr

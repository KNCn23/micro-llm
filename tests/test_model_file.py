"""Damaged model files must be rejected cleanly by C and by the reference."""
import struct
import zlib

import numpy as np
import pytest

from conftest import MODELS, run
from microllm import export
from microllm import reference as R

GOOD = MODELS["int8"].read_bytes()


def with_header(data: bytes, index: int, value: int) -> bytes:
    """Replace u32 header field `index` (0 = version) without fixing the CRC."""
    off = 4 + 4 * index
    return data[:off] + struct.pack("<I", value) + data[off + 4:]


def resealed(body: bytes) -> bytes:
    """GOOD's header with a new payload and a matching CRC and size."""
    hdr = bytearray(GOOD[:64])
    struct.pack_into("<II", hdr, 40, len(body), zlib.crc32(body))
    return bytes(hdr) + body


def flip(data: bytes, pos: int) -> bytes:
    return data[:pos] + bytes([data[pos] ^ 0x40]) + data[pos + 1:]


BODY = GOOD[64:]
BAD = {
    "empty": (b"", "too short"),
    "half header": (GOOD[:30], "too short"),
    "bad magic": (b"GGUF" + GOOD[4:], "bad magic"),
    "version 2": (with_header(GOOD, 0, 2), "version"),
    "dtype 7": (with_header(GOOD, 1, 7), "dtype"),
    "zero dim": (with_header(GOOD, 3, 0), "dimensions"),
    "huge vocab": (with_header(GOOD, 2, 1 << 30), "dimensions"),
    "heads do not divide dim": (with_header(GOOD, 5, 3), "dimensions"),
    "merge count": (with_header(GOOD, 8, 5), "merge count"),
    "truncated": (GOOD[:-100], "expected"),
    "trailing bytes": (GOOD + b"\0" * 8, "expected"),
    "flipped weight byte": (flip(GOOD, len(GOOD) // 2), "checksum"),
    "flipped crc": (flip(GOOD, 44), "checksum"),
    "merge refers forward": (resealed(struct.pack("<HH", 900, 901) + BODY[4:]), "later token"),
}


@pytest.mark.parametrize("name", list(BAD))
def test_c_rejects_damaged_file(exe, tmp_path, name):
    data, msg = BAD[name]
    f = tmp_path / "bad.mllm"
    f.write_bytes(data)
    r = run(exe, "generate", f, "-p", "Once", "-n", 5, check=False)
    assert r.returncode == 2, r.stderr
    assert r.stderr.startswith(b"error:")
    assert msg.encode() in r.stderr, r.stderr
    assert r.stdout == b""


@pytest.mark.parametrize("name", list(BAD))
def test_reference_rejects_damaged_file(tmp_path, name):
    f = tmp_path / "bad.mllm"
    f.write_bytes(BAD[name][0])
    with pytest.raises(R.FormatError):
        R.Model(f)


def test_missing_file(exe, tmp_path):
    r = run(exe, "info", tmp_path / "nope.mllm", check=False)
    assert r.returncode == 2 and b"cannot open" in r.stderr


def test_info_reads_header(exe):
    out = run(exe, "info", MODELS["fp32"]).stdout.decode()
    assert "dtype fp32" in out and "vocab 1024" in out


def test_quantize_rows_error_bound():
    w = np.random.default_rng(0).standard_normal((64, 96)).astype(np.float32)
    w[3] = 0                                     # an all-zero row must not divide by 0
    q, s = export.quantize_rows(w)
    assert q.dtype == np.int8 and np.abs(q).max() <= 127
    err = np.abs(q.astype(np.float32) * s[:, None] - w)
    assert (err <= s[:, None] / 2 + 1e-7).all()
    assert (q[3] == 0).all()

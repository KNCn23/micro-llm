"""Builds the C runtime once per test session.

The compiler comes from $CC (default "cc"); e.g. CC="zig cc" on Windows.
"""
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"fp32": ROOT / "models" / "model_fp32.mllm",
          "int8": ROOT / "models" / "model_int8.mllm"}
CFLAGS = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off"]


@pytest.fixture(scope="session")
def exe(tmp_path_factory):
    out = tmp_path_factory.mktemp("bin") / ("micro_llm.exe" if os.name == "nt" else "micro_llm")
    cc = shlex.split(os.environ.get("CC", "cc"), posix=os.name != "nt")
    src = [str(ROOT / "c" / "main.c"), str(ROOT / "c" / "micro_llm.c")]
    libs = [] if sys.platform == "win32" else ["-lm"]
    subprocess.run(cc + CFLAGS + ["-o", str(out)] + src + libs, check=True)
    return str(out)


def run(exe, *args, check=True):
    return subprocess.run([exe, *map(str, args)], capture_output=True, check=check)

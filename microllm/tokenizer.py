"""Byte-level BPE tokenizer, trained from scratch.

Vocabulary layout (vocab_size = 256 + n_merges + 1):
  0..255                 raw bytes
  256..256+n_merges-1    merged pairs, in merge order (= priority)
  256+n_merges           <eos>, separates stories and starts every prompt

Text is first cut into chunks and merges never cross a chunk boundary.
A chunk is  ' '?[A-Za-z]+  |  ' '?[0-9]+  |  any single byte.
Encoding repeatedly merges the adjacent pair with the lowest merge rank,
leftmost first. The C runtime implements exactly this rule.
"""
from __future__ import annotations

import re
from collections import Counter

CHUNK_RE = re.compile(rb" ?[A-Za-z]+| ?[0-9]+|[\x00-\xff]", re.DOTALL)


def chunks(data: bytes) -> list[bytes]:
    return CHUNK_RE.findall(data)


class Tokenizer:
    def __init__(self, merges: list[tuple[int, int]]):
        self.merges = list(merges)
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.eos = 256 + len(self.merges)
        self.vocab_size = self.eos + 1
        self.pieces = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.pieces.append(self.pieces[a] + self.pieces[b])
        self._cache: dict[bytes, list[int]] = {}

    # ------------------------------------------------------------------ #
    @classmethod
    def train(cls, texts, n_merges: int, verbose: bool = False) -> "Tokenizer":
        words = Counter()
        for t in texts:
            words.update(chunks(t.encode("utf-8")))
        seqs = {tuple(w): n for w, n in words.items()}
        merges = []
        for step in range(n_merges):
            pairs = Counter()
            for s, n in seqs.items():
                for p in zip(s, s[1:]):
                    pairs[p] += n
            if not pairs:
                break
            # highest count wins; ties go to the smallest pair (deterministic)
            best = min(pairs, key=lambda p: (-pairs[p], p))
            new_id = 256 + len(merges)
            merges.append(best)
            nxt = {}
            for s, n in seqs.items():
                if len(s) < 2:
                    nxt[s] = n
                    continue
                out, i = [], 0
                while i < len(s):
                    if i + 1 < len(s) and (s[i], s[i + 1]) == best:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                t = tuple(out)
                nxt[t] = nxt.get(t, 0) + n
            seqs = nxt
            if verbose and step % 100 == 0:
                print(f"merge {step:4d}: {cls._show(merges)!r}")
        return cls(merges)

    @staticmethod
    def _show(merges):
        pieces = [bytes([i]) for i in range(256)]
        for a, b in merges:
            pieces.append(pieces[a] + pieces[b])
        return pieces[-1]

    # ------------------------------------------------------------------ #
    def _encode_chunk(self, chunk: bytes) -> list[int]:
        ids = list(chunk)
        while len(ids) > 1:
            best, best_i = None, -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best):
                    best, best_i = r, i
            if best is None:
                break
            ids[best_i:best_i + 2] = [256 + best]
        return ids

    def encode(self, text: str | bytes) -> list[int]:
        data = text.encode("utf-8") if isinstance(text, str) else text
        out: list[int] = []
        for c in chunks(data):
            ids = self._cache.get(c)
            if ids is None:
                ids = self._encode_chunk(c)
                if len(self._cache) < 200_000:
                    self._cache[c] = ids
            out.extend(ids)
        return out

    def decode_bytes(self, ids) -> bytes:
        return b"".join(self.pieces[i] for i in ids if i != self.eos)

    def decode(self, ids) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

#!/usr/bin/env python3
"""Independent streaming corpus counts; no benchmark vocabulary code reused."""
import collections
from pathlib import Path

corpus = Path(__file__).resolve().parent / 'text8'
counts = collections.Counter()
tail = b''
with corpus.open('rb') as f:
    while chunk := f.read(1024 * 1024):
        words = (tail + chunk).split(b' ')
        tail = words.pop()
        counts.update(w for w in words if w)
# Source ReadWord discards a final unterminated token when feof is set.
kept = {w: n for w, n in counts.items() if n >= 5}
assert len(kept) + 1 == 71291  # source adds </s>, even with zero count
assert sum(kept.values()) == 16718843
print(f'PASS independent exact-text8 vocabulary: {len(kept)+1} words, {sum(kept.values())} retained occurrences')

#!/usr/bin/env python3
"""Independently validate completed standard output against exact text8."""
import collections
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

root = Path(__file__).resolve().parent
counts = collections.Counter()
digest = hashlib.md5()
tail = b''
size = 0
with (root / 'text8').open('rb') as f:
    while chunk := f.read(1024 * 1024):
        digest.update(chunk)
        size += len(chunk)
        words = (tail + chunk).split(b' ')
        tail = words.pop()
        counts.update(w for w in words if w)
# Original ReadWord drops the last token if not terminated by a delimiter.
assert size == 100000000 and digest.hexdigest() == '3bea1919949baf155f99411df5fada7e'
expected = {w: n for w, n in counts.items() if n >= 5}
expected[b'</s>'] = 0
assert len(expected) == 71291 and sum(expected.values()) == 16718843
seen = set()
finite_count = 0
maximum = 0.0
squared_norm = 0.0
previous_frequency = math.inf
with (root / 'vectors.bin').open('rb') as f:
    header = f.readline()
    assert header == b'71291 200\n', header
    for row in range(71291):
        word = bytearray()
        while True:
            byte = f.read(1)
            assert byte, f'truncated word at row {row}'
            if byte == b' ':
                break
            word.extend(byte)
            assert len(word) < 100, f'invalid word framing at row {row}'
        word = bytes(word)
        assert word in expected and word not in seen, (row, word)
        if row == 0:
            assert word == b'</s>'
        else:
            assert expected[word] <= previous_frequency, (row, word)
            previous_frequency = expected[word]
        seen.add(word)
        raw = f.read(800)
        assert len(raw) == 800, f'truncated vector at row {row}'
        values = struct.unpack('<200f' if sys.byteorder == 'little' else '>200f', raw)
        assert all(math.isfinite(v) for v in values), (row, word)
        finite_count += len(values)
        maximum = max(maximum, max(abs(v) for v in values))
        squared_norm += math.fsum(v * v for v in values)
        assert f.read(1) == b'\n', f'invalid newline at row {row}'
    assert f.read(1) == b'', 'unexpected trailing binary data'
assert seen == expected.keys() and finite_count == 14258200
binary_digest = hashlib.sha256()
with (root / 'vectors.bin').open('rb') as f:
    while chunk := f.read(1024 * 1024):
        binary_digest.update(chunk)
print(json.dumps({
    'status': 'PASS',
    'corpus_md5': digest.hexdigest(),
    'vocabulary_entries': len(seen),
    'dimensions': 200,
    'finite_float_values': finite_count,
    'retained_corpus_occurrences': sum(expected.values()),
    'binary_bytes': (root / 'vectors.bin').stat().st_size,
    'binary_sha256': binary_digest.hexdigest(),
    'max_abs_vector_value': maximum,
    'sum_squared_vector_values': squared_norm,
    'checks': 'exact vocabulary set, unique words, descending frequencies, binary framing, complete EOF, all floats finite'
}, indent=2))

#!/usr/bin/env python3
"""Check I/O and initialization independently of the training implementation."""
from pathlib import Path
import collections
import math
import struct

root = Path(__file__).resolve().parent
counts = collections.Counter((root / 'smoke-corpus.txt').read_text().split())
counts['</s>'] = 1
expected = {w: n for w, n in counts.items() if w == '</s>' or n >= 5}
vocab = dict(line.split() for line in (root / 'smoke-vocab.txt').read_text().splitlines())
assert {w: int(n) for w, n in vocab.items()} == expected
lines = (root / 'smoke-init.txt').read_text().splitlines()
assert tuple(map(int, lines[0].split())) == (12, 17)
initial = {}
exact_initial = {}
k = 0
for line in lines[1:]:
    word, *values = line.split()
    assert len(values) == 17
    initial[word] = []
    exact_initial[word] = []
    for value in values:
        k += 1
        # Closed-form affine recurrence; does not replay production InitNet.
        a_power = pow(1664525, k)
        seed = (a_power + 1013904223 * ((a_power - 1) // 1664524)) % (1 << 32)
        expected_value = ((seed % 65536) / 65536 - 0.5) / 17
        assert abs(float(value) - expected_value) <= 1e-3 * max(1, abs(expected_value))
        initial[word].append(float(value))
        exact_initial[word].append(expected_value)
data = (root / 'smoke-vectors.bin').read_bytes()
header, data = data.split(b'\n', 1)
assert header == b'12 17'
changed = 0
for _ in range(12):
    word, data = data.split(b' ', 1)
    values = struct.unpack('<17f', data[:68])
    assert all(math.isfinite(v) for v in values)
    changed += sum(abs(v - x) > 1e-5 for v, x in zip(values, initial[word.decode()]))
    assert data[68:69] == b'\n'
    data = data[69:]
assert data == b'' and changed > 0
classes = dict(line.split() for line in (root / 'smoke-classes.txt').read_text().splitlines())
assert classes.keys() == expected.keys()
assert all(0 <= int(c) < 3 for c in classes.values())
# Independent spherical K-means: group vectors, normalize summed centers,
# assign using math.fsum. Source's count+1 averaging cancels on normalization.
words = list(initial)
assignments = [i % 3 for i in range(len(words))]
for _ in range(10):
    centers = []
    for group in range(3):
        members = [exact_initial[w] for w, label in zip(words, assignments) if label == group]
        center = [math.fsum(v[c] for v in members) for c in range(17)]
        norm = math.sqrt(math.fsum(v*v for v in center))
        centers.append([v / norm for v in center] if norm else [math.nan] * 17)
    assignments = [max(range(3), key=lambda g: math.fsum(a*b for a,b in zip(exact_initial[w], centers[g]))) for w in words]
assert {w: int(c) for w, c in classes.items()} == dict(zip(words, assignments))
print(f'PASS independent vocabulary counts, 204 closed-form initialization values, binary framing/finite weights ({changed} changed), 10-iteration K-means oracle')

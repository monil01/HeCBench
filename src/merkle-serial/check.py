"""Independent canonical big-integer oracle; no CUDA arithmetic/reduction chain.

Constants are the published benchmark parameters. Tree indexing intentionally
follows the CUDA sliding windows, not a conventional binary Merkle tree.
"""
import pathlib
import re
import subprocess
import sys

P = 2**64 - 2**32 + 1
INV = pow(7, -1, P - 1)
text = pathlib.Path(__file__).with_name('constants.hpp').read_text()
def constants(name):
    body = re.search(rf'{name}\[\d+\] = \{{(.*?)\}};', text, re.S)[1]
    return [int(x) for x in re.findall(r'(\d+)ul+', body)]
MDS, A, B = (constants(name) for name in ('MDS', 'ARK1', 'ARK2'))
assert (len(MDS), len(A), len(B)) == (144, 84, 84)
assert 7 * INV % (P - 1) == 1

def mix(s):
    return [sum(MDS[r * 12 + j] * s[j] for j in range(12)) % P
            for r in range(12)]

def permutation(s):
    for r in range(7):
        s = mix([pow(x, 7, P) for x in s])
        s = [pow((x + A[r * 12 + j]) % P, INV, P) for j, x in enumerate(s)]
        s = [(x + B[r * 12 + j]) % P for j, x in enumerate(mix(s))]
    return s

def merge(window):
    assert len(window) == 8
    return permutation(window + [0, 0, 0, 8])[:4]

binary = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else './main').resolve()
cases = {}
for line in subprocess.check_output([str(binary), '--smoke', '--dump'], text=True).splitlines():
    fields = line.split()
    if not fields:
        continue
    if fields[0] == 'case':
        n = int(fields[1]); cases[n] = ([], [])
    elif fields[0] in ('leaf', 'node'):
        idx, value = map(int, fields[1:])
        arr = cases[n][fields[0] == 'node']
        assert idx == len(arr) + (4 if fields[0] == 'node' else 0)
        arr.append(value)
nodes_checked = 0
for n, (leaves, actual) in cases.items():
    assert len(leaves) == n * 4 and len(actual) == (n - 1) * 4
    assert all(1 <= x <= P for x in leaves)
    expected = [0] * (n * 4)
    # Descending heap traversal differs from the production level traversal.
    for node in range(n - 1, 0, -1):
        offset = 1 << (node.bit_length() - 1)
        idx = node - offset
        source = leaves if offset == n // 2 else expected
        start = idx * 2 + (0 if offset == n // 2 else offset * 8)
        expected[node * 4:node * 4 + 4] = merge(source[start:start + 8])
    assert [x % P for x in actual] == expected[4:], f'tree mismatch at {n}'
    nodes_checked += n - 1
    print(f'oracle: {n} leaves, every {n - 1} intermediate node agrees exactly modulo P')
assert set(cases) == {64, 128, 256}

field_count = hash_count = 0
probe = binary.with_name('check_fields')
for line in subprocess.check_output([str(probe)], text=True).splitlines():
    f = line.split()
    if f[0] == 'field':
        a, b, plus, times, seventh, inverse = map(int, f[1:])
        assert plus % P == (a + b) % P
        assert times % P == (a * b) % P
        assert seventh % P == pow(a, 7, P)
        assert inverse % P == pow(a, INV, P)
        field_count += 1
    else:
        count = int(f[1]); actual = list(map(int, f[2:]))
        s = [0] * 11 + [count]
        for j in range(count):
            s[j % 8] = (s[j % 8] + j * j + 1) % P
            if j % 8 == 7: s = permutation(s)
        if count % 8: s = permutation(s)
        assert [x % P for x in actual] == s[:4], f'hash mismatch at {count}'
        hash_count += 1
print(f'PASS: {nodes_checked} nodes, {field_count} field/exponent cases, {hash_count} hash lengths')

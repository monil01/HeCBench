#!/usr/bin/env python3
"""Validate actual captured fields using Python's independent byte matcher."""
import array
from pathlib import Path
import struct
import sys

payload = Path(sys.argv[1]).read_bytes()
magic, nt, np, repetitions, groups, maximum, found, mode = struct.unpack_from('=8I', payload)
assert magic == 0x53535331 and repetitions > 0 and mode in (1, 3)
assert groups == (nt - np + maximum) // maximum
offset = 32
pattern = payload[offset:offset+np]
offset += np
text = payload[offset:offset+nt]
offset += nt
counts = struct.unpack_from('=' + str(groups) + 'I', payload, offset)
offset += groups*4
hits = array.array('I')
hits.frombytes(payload[offset:])
assert len(hits) == found == sum(counts)
# bytes.lower is ASCII-only, handles all256 byte values independently.
t, p = text.lower(), pattern.lower()
expected = []
start = 0
while True:
    hit = t.find(p, start)
    if hit < 0:
        break
    expected.append(hit)
    start = hit+1
assert sorted(hits) == expected
offset = 0
for g, count in enumerate(counts):
    assert count == sum(x//maximum == g for x in expected)
    assert all(x//maximum == g for x in hits[offset:offset+count])
    offset += count
print(f'PASS actual input={nt} pattern={np} repetitions={repetitions} groups={groups} all={found} hits/counts exact independent byte matcher')

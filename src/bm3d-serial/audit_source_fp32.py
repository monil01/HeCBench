#!/usr/bin/env python3
"""Read-only provenance audit: source arithmetic vs private host snapshot."""
import hashlib
import re
from pathlib import Path
root = Path(__file__).resolve().parent
cuda = root.parent / 'bm3d-cuda'
original_dct = (cuda/'dct8x8.cu').read_text()
original_filter = (cuda/'filtering.cu').read_text()
original_main = (cuda/'main.cu').read_text()
snapshot = (root/'source_fp32_bodies.h').read_text()

def function(text,name):
    found = re.search(r'(?:void|float|uint)\s+'+name+r'\s*\(',text)
    assert found, name
    brace = text.index('{',found.start()); level = 1; end = brace+1
    while level:
        level += (text[end]=='{')-(text[end]=='}'); end += 1
    return text[found.start():end]

def normalized(text):
    return '\n'.join(line.rstrip() for line in text.splitlines()).strip()

for name in ('InplaceDCTvector','InplaceIDCTvector'):
    a = normalized(function(original_dct,name)); b = normalized(function(snapshot,name))
    assert a == b, name
    print(name,'literal source arithmetic identical, SHA256',hashlib.sha256(a.encode()).hexdigest())
for name in ('get_block_addresses','get_block','hard_treshold_block','aggregate_block','aggregate_final'):
    a = function(original_filter,name)
    if name == 'hard_treshold_block':
        a = a.replace('blockReduceSum<uint>(shared, nonzero, tid, tcount)',
                      'capture_block_sum(shared, nonzero, tid, tcount)')
    assert normalized(a) == normalized(function(snapshot,name)), name
    print(name,'literal source body verified; GPU unsigned reduction capture only' if name=='hard_treshold_block' else 'literal source body identical')
had = original_filter[original_filter.index('template <typename IntType>'):original_filter.index('//Based on blockIdx')]
had = re.sub(r'template\s*<[^>]+>\s*','',had)
had = re.sub(r'\bIntType\b','uint',had); had = re.sub(r'\bT\b','float',had)
assert normalized(had) in normalized(snapshot)
print('ilog2/rotate/fwht: exact source bodies specialized to their original uint/float instantiations')
kaiser = original_main[original_main.index('  std::vector<float> kaiserWindow(k*k);'):original_main.index('  // Copy images to device')]
assert normalized(kaiser) in normalized(snapshot)
print('Kaiser initializer: literal source identical')
for line in original_dct.splitlines():
    if line.startswith('#define C_'): assert line in snapshot
print('All float DCT constants: literal source identical')
driver = (root/'verify_source_fp32.cpp').read_text()
assert '#include "bm3d.h"' not in driver and '#include "transforms.h"' not in driver and '#include "verify.cpp"' not in driver
print('Private golden executable has no production computation helper dependency')
for path in (cuda/'dct8x8.cu',cuda/'filtering.cu',cuda/'main.cu',root/'source_fp32_bodies.h',root/'verify_source_fp32.cpp'):
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path)
print('PASS source-FP32 provenance audit')

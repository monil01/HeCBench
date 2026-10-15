#!/usr/bin/env python3
"""Read-only source provenance/token checks, never a GPU execution claim."""
import pathlib
import re

here = pathlib.Path(__file__).resolve().parent
def text(path):
    return path.read_text()
def clean(s):
    s = re.sub(r'/\*.*?\*/|//[^\n]*', '', s, flags=re.S)
    s = re.sub(r'^\s*#pragma[^\n]*', '', s, flags=re.M)
    return s
def tokens(s):
    return re.findall(r'\w+|[^\s]', clean(s))
def body(s, marker):
    start = s.index('{', s.index(marker))
    depth = 1
    end = start+1
    while depth:
        depth += (s[end] == '{') - (s[end] == '}')
        end += 1
    return s[start+1:end-1]

omp = text(here.parent/'damage-omp/main.cpp')
cuda = text(here.parent/'damage-cuda/main.cu')
ref = text(here.parent/'damage-cuda/reference.h')
kernel = text(here/'kernel.cpp')
omp_kernel = text(here.parent/'damage-omp/kernel.h')
cuda_kernel = text(here.parent/'damage-cuda/kernel.h')
src = text(here/'source_cpu.cpp')
for original in (omp, cuda):
    assert tokens(body(original, 'double LCG_random_double')) == tokens(body(kernel, 'double LCG_random_double'))
assert tokens(body(ref, 'for (int i = 0; i < m; i++)')) == tokens(body(src, 'for (int i = 0; i < m; i++)'))
optimized = clean(body(kernel, 'void damage_of_node_optimized')).replace('++calls[1];', '')
assert tokens(optimized) == tokens(body(omp_kernel, 'void damage_of_node_optimized'))
for original in (omp_kernel, cuda_kernel):
    for expression in ('local_cache[local_id] += local_cache[local_id + i];',
                       'damage[nid] = 1.0 - (double) neighbours / (double) (family[nid]);'):
        assert expression in original and expression in kernel
assert 'for (int i = BLOCK_SIZE/2; i > 0; i /= 2)' in kernel
assert 'for (int local_id = 0; local_id < i; ++local_id)' in kernel
assert 'global_id < n ? (nlist[global_id] != -1 ? 1 : 0) : 0' in kernel
assert 'if (i*BLOCK_SIZE+j < n)' in kernel
assert 'family[i] = s + 1 + s * LCG_random_double(seed);' in kernel
assert './$(TARGET) 50000000 1000' in text(here/'Makefile')
for file in ('kernel.cpp', 'source_cpu.cpp', 'main.cpp', 'damage.h', 'check.cpp'):
    s = clean(text(here/file))
    assert not re.search(r'omp\.h|cuda\.h|#\s*pragma|std::thread|std::async|_mm\w*|\btemplate\s*<', s), file
    assert not re.search(r'#\s*include\s*[<"]\.\./', s), file
assert 'source_cpu(' not in body(kernel, 'void damage_of_node(')
assert 'source_cpu(' not in body(kernel, 'void damage_of_node_optimized(')
print('PASS source audit: literal CPU loop + LCG both drivers + optimized OMP body tokens; tree stages/guards/ratio; standalone scalar build')
print('P1 tail guard: original initializer UB excluded; OMP optimized integer-reduction semantics, not pinned CUB internals; GPU unavailable/not executed')

#!/usr/bin/env python3
"""Read-only source audit; no GPU execution/parity claim."""
from pathlib import Path
import re
here=Path(__file__).resolve().parent
original=(here.parent/'convolution1D-omp/main.cpp').read_text()
cuda=(here.parent/'convolution1D-cuda/main.cu').read_text()
local=(here/'kernels.cpp').read_text()
driver=(here/'main.cpp').read_text()
def tok(s):
    return re.findall(r'[A-Za-z_]\w*|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?[fF]?|[^\s]',re.sub(r'//[^\n]*|/\*.*?\*/','',s,flags=re.S))
def function(s,name):
    start=s.index('void '+name+'(');p=s.index('{',start);depth=1;end=p+1
    while depth:
        depth+=(s[end]=='{')-(s[end]=='}');end+=1
    return s[start:end]
plain=re.sub(r'^\s*#pragma[^\n]*\n','\n',original,flags=re.M)
clean=local
for i in range(3):clean=clean.replace(f'++physical_calls[{i}];','')
assert tok(function(plain,'conv1d'))==tok(function(clean,'conv1d'))
assert tok(function(original,'reference'))==tok(function((here/'source_cpu.h').read_text(),'reference'))
print('TOKEN EXACT basic kernel and entire local CPU reference')
# Literal source load statements, including both zero-filled halos.
load_begin='int n = mask_width / 2;'
load_end='tile[lid + dim + n] = halo_right >= input_width ? 0 : in[halo_right];'
def region(text,start,end):return text[text.index(start):text.index(end)+len(end)]
assert tok(region(plain,load_begin,load_end))==tok(region(local,load_begin,load_end))
compute_begin='T s = 0;'
compute_end='out[i] = s;'
ot=function(plain,'conv1d_tiled');lt=function(local,'conv1d_tiled')
assert tok(region(ot,compute_begin,compute_end))==tok(region(lt,compute_begin,compute_end))
oc=function(plain,'conv1d_tiled_caching');lc=function(local,'conv1d_tiled_caching')
assert tok(region(oc,'int this_tile_start',compute_end))==tok(region(lc,'int this_tile_start',compute_end))
assert 'tile[lid] = in[i];' in oc and 'tile[lid] = in[i];' in lc
assert lt.index('for (int lid = 0')<lt.index('tile[n + lid]')<lt.index('T s = 0;')
assert lt.count('for (int lid = 0')==2 and lc.count('for (int lid = 0')==2
assert 'bid < input_width / BLOCK_SIZE' in lt and 'bid < input_width / BLOCK_SIZE' in lc
print('TOKEN EXACT halo-load/full-tile compute and cached-tile compute; two distinct lane phases per team')
for name in ['conv1d','conv1d_tiled','conv1d_tiled_caching']:
    assert local.count('template void '+name+'<')==15,name
    assert len(re.findall(r'\b'+name+r'<T,',driver))==5,name
assert 'srand(123);' in driver and 'a[i] = rand() % 256;' in driver
assert 'mask[i] = 1;' in driver
assert './$(program) 134217728 1000' in (here/'Makefile').read_text()
assert '134217728 1000' in (here.parent/'convolution1D-cuda/Makefile').read_text()
assert 'fabs(s - d_out[i]) > 1e-3' in (here/'source_cpu.h').read_text()
for p in list(here.glob('*.cpp'))+list(here.glob('*.h')):
    assert not re.search(r'#\s*include\s*[<"][^>"\n]*(?:omp\.h|cuda|\.\./)',p.read_text()),p
print('ALL3families x5blocks x3types, original four masks/RNG/native tolerance, separate kernel TU, no sibling dependencies: PASS')
print('CUDA audited read-only; no GPU bitwise/performance claim')

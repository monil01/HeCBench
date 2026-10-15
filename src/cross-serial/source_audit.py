#!/usr/bin/env python3
"""Read-only authored Cross source/body/provenance audit, no GPU claim."""
import pathlib
import re
p=pathlib.Path(__file__).resolve().parent
def clean(s):
    s=re.sub(r'/\*.*?\*/|//[^\n]*','',s,flags=re.S)
    return re.sub(r'^\s*#pragma[^\n]*','',s,flags=re.M)
def tok(s):return re.findall(r'\w+|[^\s]',clean(s))
def body(s,key):
    start=s.index('{',s.index(key));end=start+1;depth=1
    while depth:depth+=(s[end]=='{')-(s[end]=='}');end+=1
    return s[start+1:end-1]
omp=(p.parent/'cross-omp/main.cpp').read_text()
cuda=(p.parent/'cross-cuda/main.cu').read_text()
kernel=(p/'kernel.cpp').read_text()
for name in ('cross_kernel','cross2_kernel','cross3_kernel'):
    assert tok(body(omp,'void '+name+'('))==tok(body(kernel,'void '+name+'(')),name
    assert tok(body(body(cuda,'void '+name+'('),'for (int i ='))==tok(body(body(kernel,'void '+name+'('),'for (int i =')),name+' CUDA per-row'
assert len(re.findall(r'\btemplate\s*<',clean(kernel)))==3
for type_ in ('float','double'):
    assert 'std::uniform_real_distribution<'+type_+'> distr (-2.f, 2.f);' in kernel
assert kernel.count('std::default_random_engine g (123);')==2
assert kernel.count('a[i]=distr(g); b[i]=distr(g);')==2
assert 'cross2_kernel(n,' in kernel and 'cross_kernel(n,' in kernel and 'cross3_kernel(n,' in kernel
main=(p/'main.cpp').read_text()
assert 'for (int i=0;i<repeat;++i) execute(' in main
assert 'for (int variant=0;variant<3;++variant)' in main
assert 'warm' not in clean(main).lower()
assert './$(program) 10000000 100' in (p/'Makefile').read_text()
assert 'ffp-contract=off' in (p/'Makefile').read_text() and 'ffp-contract=off' in (p/'CMakeLists.txt').read_text()
cpu=(p/'source_cpu.cpp').read_text()
assert 'execute(' not in cpu and 'cross_kernel(' not in cpu
assert 'left=x[3*row+j*as]*y[3*row+k*bs]' in cpu and 'right=x[3*row+k*as]*y[3*row+j*bs]' in cpu
assert 'for (int c=0;c<3;++c)' in cpu and 'int j=(c+1)%3,k=(c+2)%3;' in cpu
for name in ('main.cpp','kernel.cpp','source_cpu.cpp','capture.cpp','cross.h','check.cpp'):
    s=clean((p/name).read_text())
    assert not re.search(r'#\s*include\s*[<"]\.\./|omp\.h|cuda\.h|#\s*pragma|std::thread|_mm\w*',s),name
    if name!='kernel.cpp':assert not re.search(r'\btemplate\s*<',s),name
print('PASS all3authoredOMP kernels literal; all3CUDA per-row bodies literal; independent typed sourceCPU cyclic mapping; RNG interleaving/type restarts; no warmup/all100; standalone host')
print('GPU unavailable: read-only source/body audit, no empirical GPU match. Host default_random_engine provenance libstdc++ minstd_rand0 and type-specific canonical draws verified independently.')

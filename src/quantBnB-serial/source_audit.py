#!/usr/bin/env python3
"""Read-only literal source proof; no vendor/undefined/GPU parity claim."""
import pathlib
import re
p=pathlib.Path(__file__).resolve().parent
def clean(s):return re.sub(r'/\*.*?\*/|//[^\n]*','',s,flags=re.S)
def tokens(s):return re.findall(r'\w+|[^\s]',clean(s))
def body(s,key):
    a=s.index('{',s.index(key));b=a+1;depth=1
    while depth:depth+=(s[b]=='{')-(s[b]=='}');b+=1
    return s[a+1:b-1]
omp=(p.parent/'quantBnB-omp/main.cpp').read_text()
cuda=(p.parent/'quantBnB-cuda/main.cu').read_text()
kernel=(p/'kernel.cpp').read_text();cpu=(p/'source_cpu.cpp').read_text();main=(p/'main.cpp').read_text()
for original in (omp,cuda):
    for local in (kernel,cpu):assert tokens(body(original,'dQuantize('))==tokens(body(local,'dQuantize('))
assert (p/'code.h').read_bytes()==(p.parent/'quantBnB-cuda/code.h').read_bytes()
assert len(re.findall(r'\btemplate\s*<',clean(kernel)))==1 and len(re.findall(r'\btemplate\s*<',clean(cpu)))==1
assert 'dQuantize<1>' not in kernel+cpu
assert 'source_cpu(' not in body(kernel,'void quantize_kernel')
assert 'quantize_one(' not in body(cpu,'uint8_t source_cpu')
assert 'std::mt19937 gen{19937};' in cpu and 'std::normal_distribution<float> d{0.f,1.f};' in cpu
assert tokens(body(cpu,'for(size_t i=0;i<n;++i)'))==tokens('A[i]=d(gen); ref[i]=source_cpu(table,A[i]);')
assert 'for(int i=0;i<repeat;++i)quantize_kernel(' in main and 'memcmp(out.data(),ref.data(),n)' in main
assert './$(program) 16777216 100' in (p/'Makefile').read_text()
for name in ('main.cpp','kernel.cpp','source_cpu.cpp','capture.cpp','quant.h','check.cpp'):
    s=clean((p/name).read_text());assert not re.search(r'#\s*include\s*[<"]\.\./|omp\.h|cuda\.h|#\s*pragma|std::thread|_mm\w*',s),name
    if name not in ('kernel.cpp','source_cpu.cpp'):assert not re.search(r'\btemplate\s*<',s),name
print('PASS OMP/CUDA dQuantize bodies literal in separate production/sourceCPU; STOCHASTIC0 only; owned code.h exact; FP32 midpoint/order/init interleaving/seed19937/full100/default standalone')
print('Final pivot parity:127 +/-64 +/-32 +/-16 +/-8 +/-4 +/-2 +/-1 is even; strict midpoint inequalities retain that even pivot at equality. No GPU/undefined CUDA load parity claimed.')

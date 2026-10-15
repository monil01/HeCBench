from pathlib import Path
import re
r=Path(__file__).resolve().parents[2];s=r/'src/scatterThrust-serial';o=(r/'src/scatterThrust-cuda/main.cu').read_text();m=(s/'main.cpp').read_text();k=(s/'kernel.cpp').read_text();c=(s/'source_cpu.cpp').read_text()
for x in ['thrust::scatter(t_src, t_src+num_elems, t_idx, t_out)','h_idx[i] = num_elems - 1 - i','h_src[i] = i','cudaMemset(d_out, 0','scatter<int8_t>','scatter<int16_t>','scatter<int32_t>','scatter<int64_t>','scatter<float>','scatter<double>']:assert x in o,x
for x in ['source_initialize(type,n,h_idx,h_src)','std::memcpy(d_idx,h_idx','std::memcpy(d_src,h_src','std::memcpy(h_out,d_out','for(int i=0;i<repeat;i++)','std::memset(d_out,0,bytes)','scatter_copy(type,n,d_idx,d_src,d_out)']:assert x in m,x
assert m.index('std::memset(d_out,0,bytes)')<m.index('auto start=std::chrono')<m.index('scatter_copy(type,n,d_idx,d_src,d_out)')<m.index('auto end=std::chrono')
assert k.count('[idx[i]]')==6 and 'n-1-i' not in k
assert 'std::srand(123)' in c and 'std::rand(' not in c
assert './$(program) 10000000 100' in (s/'Makefile').read_text()
assert (s/'LICENSE').read_bytes()==(r/'LICENSE').read_bytes()
for p in s.glob('*.cpp'):assert not re.search(r'template\s*<|#pragma\s+omp|#include\s*[<"]omp.h|#include\s*"\.\./',p.read_text())
print('PASS sourceAPI all6dtype actualindexedstore/clearsOUTSIDEclock/6sourcebuffers/copies/no authoredclosedform-or-templates/license/host-only; not Thrust GPU internals or measured parity')

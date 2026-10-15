from pathlib import Path
import re
r=Path(__file__).resolve().parents[2];s=r/'src/filter-serial';o=(r/'src/filter-omp/main.cpp').read_text();k=(s/'kernel.cpp').read_text();m=(s/'main.cpp').read_text()
for x in ['pos = l_n++','old = nres[0]','nres[0] += l_n','pos += l_n','filtered_data[pos] = d','nres[0] = 0','std::shuffle(input.begin(), input.end(), g)']:assert x in o,x
for x in ['int nres=0','int local_count=0','position[lane]=local_count++','int old=nres;nres+=local_count;local_count=old','position[lane]+local_count','dst[pos]=value[lane]','for(int64_t base=0;base<n;base+=block_size)']:assert x in k,x
for x in ['g.seed(19937)','std::shuffle(input.begin(),input.end(),g)','for(int i=0;i<repeat;i++)nres=filter_shared','std::sort(h_output.begin()','std::sort(output.begin()','std::equal(h_output.begin()']:assert x in m,x
assert './$(program) 100000000 256 100' in (s/'Makefile').read_text()
for p in s.glob('*.cpp'):assert not re.search(r'template\s*<|#pragma\s+omp|#include\s*[<"]omp.h|#include\s*"\.\./',p.read_text())
assert (r/'LICENSE').read_text() in (s/'LICENSE').read_text()
print('PASS preferredOMP shared-memory localrank/globalreservation/store publications, countreset/100m256100/RNG/bothsorts/sourceCPU/host-only/not CUDA-onlyglobalaggregate claim')

from pathlib import Path
import re,hashlib
root=Path(__file__).resolve().parents[2];s=root/'src/unfold-serial'
omp=(root/'src/unfold-omp/main.cpp').read_text();cuda=(root/'src/unfold-cuda/main.cu').read_text();k=(s/'kernel.cpp').read_text();m=(s/'main.cpp').read_text()
for x in ['idx += n_threads;','if (idx < total_n_elems)','launch_unfold_backward_kernel<64, 4>','*grad_out_data +=','left_fold_idx','right_fold_idx']:
 assert x in omp,x
for x in ['for(int tid=0;tid<64;tid++)','for(int slot=0;slot<4;slot++)','if(idx<n)','idx+=64','(int(n)+255)/256','*grad_out_data +=']:
 assert x in k,x
assert 'for (int i = 0; i < repeat; i++)' in m and 'unfold_backward_internal(grad_out, grad_in' in m
assert './$(program) 10000000 1000' in (s/'Makefile').read_text()
assert 'std::srand(123);' in m and 'std::rand() % 256' in m and 'std::memset(grad_out, 0' in m
assert (s/'LICENSE').read_bytes()==(root/'src/unfold-cuda/LICENSE').read_bytes()
for p in s.glob('*.cpp'):assert not re.search(r'#pragma\s+omp|#include\s*[<"]omp.h|#include\s*"\.\./|template\s*<',p.read_text())
print('PASS original64x4guard/left-right fold/cumulative source audit, seed123, full recipe, owned license/standalone no new templates; GPU unavailable')

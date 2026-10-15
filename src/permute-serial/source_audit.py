"""Read-only original/serial source equivalence checks, not GPU execution."""
import re
from pathlib import Path
root=Path(__file__).resolve().parents[2]
d=root/'src/permute-serial'
original=(root/'src/permute-omp/main.cpp').read_text()
def tokens(s):
 s=re.sub(r'//[^\n]*|/\*.*?\*/','',s,flags=re.S)
 return re.findall(r'[A-Za-z_]\w*|\d+|[^\s]',s)
cpu=original[original.index('void permuate_cpu'):original.index('\nvoid permute ')]
assert tokens(cpu)==tokens((d/'source_cpu.cpp').read_text().split('#include "permute.h"\n')[1])
kernel=original[original.index('void permute ('):original.index('\nint main(')]
kernel=re.sub(r'  #pragma omp target teams distribute parallel for \\\n   num_teams\(num_blocks\) num_threads\(block_size\) \n','',kernel)
local=(d/'kernel.cpp').read_text().split('void permute (',1)[1]
local='void permute ('+local
local=local.replace('  ++call_count;\n','').replace('  (void)num_blocks;\n','')
assert tokens(kernel)==tokens(local)
main=(d/'main.cpp').read_text()
assert 'arr[i] = ((float)std::rand() / RAND_MAX) * 2.0 - 1.0;' in main
assert 'const int tdim = 1024;' in main and 'const int cdim = 768;' in main and 'const int nh = 12;' in main
assert 'for (int i = 0; i < repeat_times; i++)' in main
for p in d.glob('*.cpp'):
 assert not re.search(r'#pragma\s+omp|#include\s*[<"]omp.h|#include\s*"\.\./',p.read_text())
assert './$(program) 8 100' in (d/'Makefile').read_text()
assert (d/'LICENSE').read_bytes()==(root/'src/permute-omp/LICENSE').read_bytes()
print('PASS literal OMP production/CPU tokens, init expression, shapes, physical repeated loop, standalone host files/license; GPU not run')

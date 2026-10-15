from pathlib import Path
import re
r=Path(__file__).resolve().parents[2];s=r/'src/shuffle-serial';o=(r/'src/shuffle-cuda/main.cu').read_text();k=(s/'kernel.cpp').read_text();m=(s/'main.cpp').read_text()
for x in ['BUF_SIZE 256','PATTERN 0xDEADBEEF','const int total = 1 << 27','bcast_shfl_xor_sg8','bcast_shfl_xor_sg16','bcast_shfl_xor_sg32','__shfl(value, 0)','__shfl_xor(value, mask)','s_offs = blockDim.x - threadIdx.x - 1']:assert x in o,x
for x in ['for(int warp=0;warp<8;warp++)','int value[32],next[32]','next[lane]=value[lane]+value[lane^mask]','std::memcpy(value,next,sizeof(value))','value[lane]=((lane&(subgroup-1))==0)?arg:0','out[32*warp+lane]=value[0]','lane_value[lane]=in[block*subgroup+lane]','lane_value[subgroup-lane-1]']:assert x in k,x
assert 'expected' not in k and 'subgroup*(subgroup-1)' not in k
for x in ['int total=1<<27','n<2LL*repeat','float(i)*10.0f','matrixTransposeCPUReference','size_t(total)*4','std::memcpy(deviceMatrix.data(),Matrix.data()']:assert x in m,x
assert './$(program) 200000 100' in (s/'Makefile').read_text()
assert (s/'LICENSE').read_text().strip()==o[:o.index('#include')].strip()
for p in s.glob('*.cpp'):assert not re.search(r'template\s*<|#pragma\s+omp|#include\s*[<"]omp.h|#include\s*"\.\./',p.read_text())
print('PASS allsource6broadcast+3block-exchange stages/fullshape/physicalwarm+repeat/explicitcopies/sourceCPU/license/host-only/no authoredtemplates; GPU not run')

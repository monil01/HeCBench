"""Mechanical read-only original OMP/CUDA CPU controls, private generated TU."""
import pathlib,sys,hashlib,json
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1]
omp=root/'src/zeropoint-omp/main.cpp';cuda=root/'src/zeropoint-cuda/main.cu';ref=root/'src/zeropoint-cuda/reference.h'
a=omp.read_text().split('int main(')[0]
a='\n'.join(x for x in a.splitlines() if '#pragma omp' not in x and '#include <omp.h>' not in x and '#include "reference.h"' not in x)
a=a.replace('void zero_point (','void source_omp (')
b=cuda.read_text().split('int main(')[0]
b=b.replace('#include <cuda.h>','').replace('#include "reference.h"','').replace('__global__ ','')
b=b.replace('void zero_point (','void source_cuda (').replace('  int i = blockIdx.x * blockDim.x + threadIdx.x;', '  for (int i=0;i<size;++i)')
# Original guard remains, including tail behavior. One source index per host loop.
c=ref.read_text().replace('void reference (','void source_reference (')
pathlib.Path(sys.argv[1]).write_text(a+'\n'+b+'\n'+c)
print(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [omp,cuda,ref]},indent=2))

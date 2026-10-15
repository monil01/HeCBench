"""Immutable source, scalar public API projection and physical-work audit."""
import pathlib,subprocess,json,hashlib,re
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1];base='9e08c7f2166c2e068dc70fd2b9487bc5c04540e6'
checks=[];hashes={}
def ck(name,v):
 checks.append({'name':name,'pass':bool(v)})
 if not v:raise RuntimeError(name)
for n in ['main.cu','Makefile','CMakeLists.txt']:
 rel='src/blockScan-cuda/'+n;d=(root/rel).read_bytes();old=subprocess.check_output(['git','show',base+':'+rel],cwd=root)
 ck('immutable '+n,d==old);hashes[rel]=hashlib.sha256(d).hexdigest()
original=(root/'src/blockScan-cuda/main.cu').read_text()
start=original.index('int Initialize(');end=original.index('\n}\n',start)+3;literal=original[start:end]
norm=lambda s:re.sub(r'\s+','',s)
control=(src/'source_control.cpp').read_text();ck('literal original CPU Initialize',norm(literal.replace('int Initialize(','int sourceInitialize(')) in norm(control))
owned=(src/'reference.cpp').read_text();ck('owned Initialize exact source arithmetic',norm(literal) in norm(owned))
ck('full original copyright/disclaimer',(src/'LICENSE').read_text().strip()==original[:original.index('#include')].strip())
kernel_original=original[original.index('__global__ void BlockPrefixSumKernel'):original.index('int Initialize(')]
ck('original ignores blockIdx','blockIdx' not in kernel_original)
m=(src/'main.cpp').read_text();b=(src/'block.cpp').read_text();k=(src/'kernel.cpp').read_text()
ck('warmups100 physical kernels','for(int i=0;i<100;++i)' in m and 'BlockPrefixSumKernel(' in m)
ck('all timed kernels','for(int i=0;i<repeat;++i)' in m)
ck('all actual grid blocks','for(unsigned block=0;block<grid;++block)' in k and 'block_step(' in k)
ck('real block counter after aggregate stores',b.index('output[TILE]=aggregate')<b.index('++work->blocks'))
ck('real kernel counter after actual loop',k.index('++work->kernels')>k.index('block_step('))
ck('explicit load/blocked/scan/store phases','shared.load[g]=input[g]' in b and 'data[k]=shared.load[k]' in b and 'shared.scan[thread]=local' in b and 'data[k]=running' in b and 'output[g]=shared.store[g]' in b)
ck('no input or prefix result cache',not re.search(r'static\s+(?:int|auto)|thread_local|unordered_map|std::map',b+k))
ck('all 18 cases and all source shapes','algorithm<3' in m and 'shape<6' in m and '{1024,512,256,128,64,32}' in m)
ck('unused host allocation preserved','h_gpu=new_host(TILE+1)' in m and 'h_gpu' not in b+k)
ck('source copyback prefix and aggregate','CompareDeviceResults(b.h_reference,b.d_out,TILE,s.first_copied)' in m and 'CompareDeviceResults(&aggregate,b.d_out+TILE,1,s.first_copied+TILE)' in m)
ck('first phase counter actualsaved','first_blocks=work.blocks;first_kernels=work.kernels' in m)
ck('source timer float expressions','elapsed*1e-6/repeat' in m and 'float(TILE)*grid_size/avg_millis/1000.0f' in m)
ck('full original recipe','./$(TARGET) 2227104 100' in (src/'Makefile').read_text())
ck('opaque noipa noLTO','noinline,noipa' in (src/'block.hpp').read_text() and '-fno-lto' in (src/'Makefile').read_text())
ck('no new templates/parallelism',not re.search(r'template\s*<|std::thread|__atomic_|immintrin|#pragma',m+b+k+(src/'alloc.cpp').read_text()))
print(json.dumps({'status':'PASS','baseline':base,'upstream_sha256':hashes,'checks':checks,'P1':'Canonical public-CUB-API scalar projection of all3integer label contracts, not GPU race/instruction/order/performance/internal algorithm reconstruction','official_primary_contracts':['https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1BlockLoad.html','https://nvidia.github.io/cccl/unstable/cub/api/classcub_1_1BlockScan.html','https://raw.githubusercontent.com/NVIDIA/cccl/main/cub/cub/block/block_store.cuh'],'cross_model':'Original Initialize source + CUB public API semantics + independent wide/closedform/phase fixtures; no local CUDA/CUB device run available'},indent=2))

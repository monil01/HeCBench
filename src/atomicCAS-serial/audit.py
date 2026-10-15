"""Read-only source policy audit, pinned to immutable original inputs."""
import pathlib, subprocess, hashlib, json, re
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1]
baseline='4e6e369a62d527e5dd1bd9d084ee0b51295192aa'
checks=[]
def ck(name,ok):
    checks.append({'name':name,'pass':bool(ok)})
    if not ok:raise RuntimeError(name)
upstream={}
for name in ['main.cu','kernels.h','Makefile','CMakeLists.txt']:
    rel='src/atomicCAS-cuda/'+name;data=(root/rel).read_bytes()
    frozen=subprocess.check_output(['git','show',baseline+':'+rel],cwd=root)
    ck('original immutable '+name,data==frozen);upstream[rel]=hashlib.sha256(data).hexdigest()
k=(src/'kernels.cpp').read_text();m=(src/'main.cpp').read_text();b=(src/'cas.cpp').read_text()
ck('nine typed CAS helpers',len(re.findall(r'^(?:S64|U64|double) atomic_(?:min|max|add)\(',k,re.M))==9)
ck('only original three kernel templates',k.count('template<typename T>')==3)
ck('only original three host templates',m.count('template<typename T>')==3)
ck('three Add calls exactly once',len(re.findall(r'testAdd\([^;]+?,1,"',m))==3)
ck('six MinMax calls repeat',len(re.findall(r'test(?:Min|Max)\([^;]+?,repeat,"',m))==6)
ck('all blocks and lanes',k.count('block<blocks')==3 and k.count('lane<lanes')==3)
ck('conditional bit publish', 'observed==compare' in b and 'memcpy(address,&publish,8)' in b)
ck('original standard recipe','./$(TARGET) 10000' in (src/'Makefile').read_text())
ck('no LTO','-fno-lto' in (src/'Makefile').read_text() and 'INTERPROCEDURAL_OPTIMIZATION FALSE' in (src/'CMakeLists.txt').read_text())
ck('no authored parallelism',not re.search(r'#pragma|__sync_|__atomic_|std::thread|immintrin|omp_get_',k+m+b))
ck('notice retained','proprietary and confidential' in m and 'proprietary and confidential' in k)
print(json.dumps({'status':'PASS','baseline':baseline,'upstream_sha256':upstream,'checks':checks,'limitations':['No CUDA compiler/device execution; source CPU adapter uses defined bit transfers under ascending scalar scheduling','Inherited proprietary NVIDIA notice retained; no relicensing','No GPU memory-order or performance equivalence claim']},indent=2))

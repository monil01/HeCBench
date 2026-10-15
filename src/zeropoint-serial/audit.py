"""Read-only immutable source/recipe/precision/work provenance audit."""
import pathlib,subprocess,hashlib,json,re
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1]
base='44b4b1f092751356500d376b60cad709c6962095'
checks=[];hashes={}
def ck(name,value):
 checks.append({'name':name,'pass':bool(value)})
 if not value:raise RuntimeError(name)
for family,names in [('omp',['main.cpp','Makefile','Makefile.aomp','Makefile.nvc','CMakeLists.txt','LICENSE']),('cuda',['main.cu','reference.h','Makefile','CMakeLists.txt','LICENSE'])]:
 for name in names:
  rel='src/zeropoint-'+family+'/'+name;data=(root/rel).read_bytes()
  original=subprocess.check_output(['git','show',base+':'+rel],cwd=root)
  ck('unchanged '+rel,data==original);hashes[rel]=hashlib.sha256(data).hexdigest()
literal=(root/'src/zeropoint-omp/main.cpp').read_text().split('int main(')[0]
literal='\n'.join(l for l in literal.splitlines() if '#pragma omp' not in l and '#include <omp.h>' not in l and '#include "reference.h"' not in l)
ck('production entire literal OMP kernel',literal.strip()==(src/'kernel.cpp').read_text().strip())
original=(root/'src/zeropoint-cuda/reference.h').read_text()
ck('entire original reference copied unchanged',(src/'reference.cpp').read_text().endswith(original))
ck('upstream license retained',(src/'LICENSE').read_bytes()==(root/'src/zeropoint-omp/LICENSE').read_bytes())
m=(src/'main.cpp').read_text();k=(src/'kernel.cpp').read_text()
ck('original scale predicate one-sided','scale[i]-scale_ref[i]>1e-3f' in m)
ck('all physical calls','for(int i=0;i<repeat;++i)zero_point' in m)
ck('RNG source draw order','std::default_random_engine g(123)' in m and 'min[i]=distr(g);max[i]=distr(g)' in m)
ck('separate CPU reference','reference(min,max,-127,127,size,true,scale_ref,zp_ref)' in m)
ck('no new framework or parallelism',not re.search(r'template\s*<|#pragma|std::thread|__atomic_|immintrin',m+k+(src/'capture.cpp').read_text()))
ck('Make original argv','./$(TARGET) 10000000 100' in (src/'Makefile').read_text())
ck('scalar opaque nonLTO','-fno-lto' in (src/'Makefile').read_text() and 'INTERPROCEDURAL_OPTIMIZATION FALSE' in (src/'CMakeLists.txt').read_text())
print(json.dumps({'status':'PASS','baseline':base,'upstream_sha256':hashes,'checks':checks,'source_precision':'Literal FP32 divisions before fabs/fmax overloads, widened FP64 products/range/endpoint calculations; nearbyint FE_TONEAREST; abs overload probe separately verifies selected host','limits':['Original generated input domain [-1,1], min/max sampled independently','Extreme finite/subnormal fixtures retain source overflow and rounding endpoint selection; no universal arbitrary-input quality claim','Native scale check intentionally remains one-sided; extra exact source/math gates are independent of native tolerance']},indent=2))

"""Read-only original source and no-workcut/precision/copy/RNG audit."""
import pathlib,subprocess,json,hashlib,re
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1];base='17c5efe9654550616b169c312fe92774c69d255d'
checks=[];hashes={}
def ck(name,v):
 checks.append({'name':name,'pass':bool(v)})
 if not v:raise RuntimeError(name)
for n in ['main.cu','utils.hpp','Makefile','CMakeLists.txt']:
 rel='src/coordinates-cuda/'+n;p=root/rel;data=p.read_bytes();old=subprocess.check_output(['git','show',base+':'+rel],cwd=root)
 ck('immutable original '+n,data==old);hashes[rel]=hashlib.sha256(data).hexdigest()
ck('owned helper unchanged upstream bytes',(src/'utils.hpp').read_bytes()==(root/'src/coordinates-cuda/utils.hpp').read_bytes())
old_owned=subprocess.check_output(['git','show',base+':src/coordinates-serial/utils.hpp'],cwd=root)
ck('owned helper NOT edited',old_owned==(src/'utils.hpp').read_bytes())
m=(src/'main.cpp').read_text();r=(src/'reference.cpp').read_text();e=(src/'element.cpp').read_text();t=(src/'transform.cpp').read_text()
ck('only original driver template',m.count('template<typename T>')==1)
ck('seed once before both types',m.count('std::srand(123)')==1 and m.index('std::srand(123)')<m.index('coordinates_transform<double>(n,repeat)')<m.index('coordinates_transform<float>(n,repeat)'))
ck('original every RNG draw','h_input[i].x=T(std::rand()%360-180);h_input[i].y=T(std::rand()%180-90)' in m)
ck('all physical production calls','for(int i=0;i<repeat;++i)transform(' in m)
ck('all host10 reference calls timed','for(int i=0;i<10;++i)reference(' in m and 'Average execution time of host transform:' in m)
ck('input/output copies present','d_input=h_input' in m and 'h_output=d_output' in m)
ck('opaque each element both types',t.count('for(int i=0;i<n;++i)')==2 and 'element_double(origin,in[i])' in t and 'element_float(origin,in[i])' in t)
ck('original host std::transform API',r.count('std::transform(in,in+n,out,to_cartesian_functor<')==2)
ck('original functor both types',e.count('to_cartesian_functor<')==2)
ck('no new production templates/parallelism',not re.search(r'template\s*<|std::thread|immintrin|__atomic_|#pragma',e+t+r+(src/'capture.cpp').read_text()))
ck('original recipe','10000000 1000' in (src/'Makefile').read_text())
ck('nonLTO scalar target','-fno-lto' in (src/'Makefile').read_text() and 'INTERPROCEDURAL_OPTIMIZATION FALSE' in (src/'CMakeLists.txt').read_text())
print(json.dumps({'status':'PASS','baseline':base,'upstream_sha256':hashes,'checks':checks,'policy':'Canonical scalar Thrust API projection, no GPU internal ordering/performance or GPU execution claim. Original helper Apache notice retained. Exact source native strictabs1e-3, all FP64 then FP32, one rand seed123, 10 physical host references per type.'},indent=2))

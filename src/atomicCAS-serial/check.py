"""Bounded prereqs only; never starts original 10000-call standard."""
import pathlib, subprocess, os, json, sys, struct, hashlib, time
src=pathlib.Path(__file__).resolve().parent
root=src.parents[1]; logs=root/'.porting-state/porting_logs/atomicCAS-serial/recovery'
logs.mkdir(parents=True,exist_ok=True)
receipts=[]
def run(name,args,expected=0,env=None):
    start=time.time(); e=os.environ.copy();e.update(env or {})
    with (logs/(name+'.log')).open('wb') as f:
        r=subprocess.run([str(x) for x in args],cwd=root,env=e,stdout=f,stderr=subprocess.STDOUT)
    (logs/(name+'.exit')).write_text(str(r.returncode)+'\n')
    receipts.append(dict(name=name,command=[str(x) for x in args],exit=r.returncode,expected=expected,elapsed=time.time()-start,environment=env or {}))
    (logs/'gates.json').write_text(json.dumps(receipts,indent=2)+'\n')
    if r.returncode!=expected:raise RuntimeError(name+' unexpected exit '+str(r.returncode))
flags=['g++','-O3','-std=c++17','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto','-I',src]
run('make-build',['make','-C',src,'-j2'])
run('source-audit',[sys.executable,src/'audit.py'])
run('source-adapter',[sys.executable,src/'source_control.py',logs/'literal.cpp'])
run('accuracy-build',flags+[src/'accuracy.cpp',logs/'literal.cpp',src/'kernels.cpp',src/'cas.cpp','-o',logs/'accuracy'])
run('fixtures',[logs/'accuracy'])
run('retry-build',flags+[src/'retry_test.cpp',src/'kernels.cpp','-o',logs/'retry'])
run('retry-fixtures',[logs/'retry'])
run('coverage-build',flags+[src/'coverage.cpp',src/'kernels.cpp','-o',logs/'coverage'])
run('coverage',[logs/'coverage'])
run('bounded-native',[src/'main','2'],env={'ATOMIC_CAS_CAPTURE':str(logs/'bounded.bin')})
run('bounded-validation',[logs/'accuracy',logs/'bounded.bin'])
run('cmake-configure',['cmake','-S',src,'-B',logs/'cmake','-DCMAKE_BUILD_TYPE=Release'])
run('cmake-build',['cmake','--build',logs/'cmake','-j2'])
run('cmake-bounded',[logs/'cmake/main','2'],env={'ATOMIC_CAS_CAPTURE':str(logs/'cmake-bounded.bin')})
run('cmake-validation',[logs/'accuracy',logs/'cmake-bounded.bin'])
san=flags[:1]+['-O1','-g','-std=c++17','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie','-I',src]
se={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
run('san-build',san+[src/'main.cpp',src/'kernels.cpp',src/'cas.cpp','-o',logs/'san-main'])
run('san-native',[logs/'san-main','2'],env=se|{'ATOMIC_CAS_CAPTURE':str(logs/'san.bin')})
run('san-accuracy-build',san+[src/'accuracy.cpp',logs/'literal.cpp',src/'kernels.cpp',src/'cas.cpp','-o',logs/'san-accuracy'])
run('san-fixtures',[logs/'san-accuracy',logs/'san.bin'],env=se)
run('san-retry-build',san+[src/'retry_test.cpp',src/'kernels.cpp','-o',logs/'san-retry'])
run('san-retry',[logs/'san-retry'],env=se)
for i,args in enumerate([[],['0'],['-1'],['x'],[''],['1x'],['2147483648'],['1','2']]):
    run('cli-'+str(i),[src/'main']+args,1)
run('capture-open',[src/'main','1'],1,{'ATOMIC_CAS_CAPTURE':str(logs/'absent/never.bin')})
run('guards-build',flags+[src/'main.cpp',src/'kernels.cpp',src/'cas.cpp',src/'guards.cpp','-Wl,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-o',logs/'guard-main'])
for i in range(1,4):run('alloc-'+str(i),[logs/'guard-main','1'],1,{'FAIL_ALLOC':str(i)})
for kind in ['WRITE','CLOSE']:run('io-'+kind,[logs/'guard-main','1'],1,{'FAIL_'+kind:'1','ATOMIC_CAS_CAPTURE':str(logs/('failed-'+kind+'.bin'))})
data=(logs/'bounded.bin').read_bytes()
assert len(data)==752
for i,offset in enumerate([0,8,24,32,104,112,120,128,136,144,152,160,680,744]):
    d=bytearray(data);d[offset]^=1;p=logs/('corrupt-'+str(i)+'.bin');p.write_bytes(d)
    run('corrupt-'+str(i),[logs/'accuracy',p],1)
for name,d in [('short',data[:-1]),('trailing',data+b'x')]:
    p=logs/(name+'.bin');p.write_bytes(d);run(name,[logs/'accuracy',p],1)
print('PASS',len(receipts),'bounded gates; full standards NOT started')

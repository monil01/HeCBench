#!/usr/bin/env python3
"""Prerequisite host/math gates. Never launches original full native."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
src=Path(__file__).resolve().parents[1];logs=Path(sys.argv[1]).resolve();logs.mkdir(parents=True,exist_ok=True)
events=[]
def run(name,args,expected=0,env=None):
    with (logs/(name+'.log')).open('wb') as f:
        p=subprocess.run([str(a) for a in args],cwd=src,env=dict(os.environ,**(env or {})),stdout=f,stderr=subprocess.STDOUT)
    (logs/(name+'.exit')).write_text(str(p.returncode)+'\n')
    events.append(dict(name=name,args=[str(a) for a in args],exit=p.returncode,expected=expected))
    (logs/'events.json').write_text(json.dumps(events,indent=2)+'\n')
    if p.returncode!=expected:raise RuntimeError(f'{name}: exit{p.returncode}, expected{expected}; {logs}')
baseline=logs/'baseline-source';baseline.mkdir(exist_ok=True)
(baseline/'CMakeLists.txt').write_bytes(subprocess.run(['git','show','HEAD:src/adjacent-serial/CMakeLists.txt'],cwd=src,capture_output=True,check=True).stdout)
run('baseline-cmake-B1',['cmake','-S',baseline,'-B',logs/'baseline-build'],expected=1)
run('make-clean',['make','clean']);run('make-build',['make','main','accuracy']);run('fixtures',['./accuracy','--fixtures'])
for k,args in enumerate([[],['17'],['17','2','3']]):run(f'arity-{k}',['./main',*args],expected=1)
for which in range(2):
    for k,bad in enumerate(['0','-1','','+1',' 1','1x','abc','2147483648','999999999999999999999999']):
        args=['17','2'];args[which]=bad;run(f'cli-{which}-{k}',['./main',*args],expected=1)
run('cli-round-overflow',['./main','2147479553','2'],expected=1)
for k in range(3):run(f'kernel-guard-{k}',['./accuracy','--guard',str(k)],expected=1)
flags=['g++','-std=c++17','-Wall','-fno-tree-vectorize','-fno-tree-slp-vectorize']
san=['-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
env={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
run('san-driver-build',flags+san+['-DADJACENT_DRIVER_ONLY','-c','main.cpp','-o',logs/'driver-san.o'])
run('san-kernels-build',flags+san+['-DADJACENT_KERNEL_ONLY','-c','main.cpp','-o',logs/'kernels-san.o'])
run('san-main-build',flags+san+[logs/'driver-san.o',logs/'kernels-san.o','-o',logs/'main-san'])
run('san-accuracy-build',flags+san+['check/accuracy.cpp',logs/'kernels-san.o','-o',logs/'accuracy-san'])
run('san-fixtures',[logs/'accuracy-san','--fixtures'],env=env)
states=logs/'san-state';states.mkdir(exist_ok=True)
run('san-native',[logs/'main-san','513','3'],env=dict(env,ADJACENT_STATE_DIR=str(states)))
run('san-validation',[logs/'accuracy-san',states,'513','3'],env=env)
run('fault-build',flags+san+[logs/'driver-san.o',logs/'kernels-san.o','check/faults.cpp','-Wl,--wrap=_ZnamRKSt9nothrow_t,--wrap=fwrite,--wrap=fclose','-o',logs/'main-fault'])
for k in range(1,16):run(f'allocation-{k}',[logs/'main-fault','17','2'],expected=1,env=dict(env,ADJACENT_FAIL_ALLOC=str(k)))
for label,path in [('missing',str(logs/'no-such-dir')),('long','x'*4095)]:
    run('io-'+label,[logs/'main-san','17','2'],expected=1,env=dict(env,ADJACENT_STATE_DIR=path))
for fault in ['WRITE','CLOSE']:
    run('io-'+fault.lower(),[logs/'main-fault','17','2'],expected=1,env=dict(env,ADJACENT_STATE_DIR=str(states),**{'ADJACENT_FAIL_'+fault:'1'}))
full=logs/'full-device';full.mkdir(exist_ok=True)
for block in [64,128,256,512,1024]:
    for phase in [0,1,2,3]:
        path=full/f'b{block}-p{phase}.bin'
        if not path.is_symlink():path.symlink_to('/dev/full')
run('io-full-device',[logs/'main-san','17','2'],expected=1,env=dict(env,ADJACENT_STATE_DIR=str(full)))
run('cmake-configure',['cmake','-S',src,'-B',logs/'cmake','-DCMAKE_BUILD_TYPE=Release'])
run('cmake-build',['cmake','--build',logs/'cmake','-j1'])
run('cmake-ctest',['ctest','--test-dir',logs/'cmake','--output-on-failure'])
cmstates=logs/'cmake-state';cmstates.mkdir(exist_ok=True)
run('cmake-native',[logs/'cmake/main','1025','3'],env={'ADJACENT_STATE_DIR':str(cmstates)})
run('cmake-validation',[logs/'cmake/accuracy',cmstates,'1025','3'])
for label,name,offset in [('schema','b64-p1.bin',0),('input','b1024-p0.bin',32),('left','b64-p1.bin',32),('right','b128-p2.bin',32),('final','b1024-p3.bin',32),('trailing','b64-p1.bin',None),('truncated','b64-p1.bin',None),('receipt','input-64.json',None)]:
    bad=logs/('bad-'+label)
    if not bad.exists():shutil.copytree(cmstates,bad)
    path=bad/name;data=bytearray(path.read_bytes())
    if label=='trailing':data+=b'X'
    elif label=='truncated':data=data[:-1]
    elif label=='receipt':data=data.replace(b'"pattern_i_mod_17_exact":true',b'"pattern_i_mod_17_exact":false')
    else:data[offset]^=1
    path.write_bytes(data);run('reject-'+label,[logs/'cmake/accuracy',bad,'1025','3'],expected=1)
print(json.dumps(dict(status='PASS',gates=len(events),original_standard_launched=False)))

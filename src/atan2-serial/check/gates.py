#!/usr/bin/env python3
"""Host prerequisite gates, never the original full 10000000/100 standard."""
import json
import os
from pathlib import Path
import subprocess
import sys
src=Path(__file__).resolve().parents[1]
logs=Path(sys.argv[1]).resolve();logs.mkdir(parents=True,exist_ok=True)
events=[]
def run(name,args,expected=0,env=None):
    with (logs/(name+'.log')).open('wb') as f:
        p=subprocess.run([str(a) for a in args],cwd=src,env=dict(os.environ,**(env or {})),stdout=f,stderr=subprocess.STDOUT)
    (logs/(name+'.exit')).write_text(str(p.returncode)+'\n')
    events.append(dict(name=name,args=[str(a) for a in args],exit=p.returncode,expected=expected))
    (logs/'events.json').write_text(json.dumps(events,indent=2)+'\n')
    if p.returncode!=expected:raise RuntimeError(f'{name}: exit {p.returncode}, expected {expected}; {logs}')
baseline=logs/'baseline-source';baseline.mkdir(exist_ok=True)
(baseline/'CMakeLists.txt').write_bytes(subprocess.run(['git','show','HEAD:src/atan2-serial/CMakeLists.txt'],cwd=src,capture_output=True,check=True).stdout)
run('baseline-cmake-B1',['cmake','-S',baseline,'-B',logs/'baseline-build'],expected=1)
run('make-clean',['make','clean'])
run('make-build',['make','main','accuracy'])
run('fixtures',['./accuracy','--fixtures'])
for k,args in enumerate([[],['17'],['17','2','3']]):run(f'arity-{k}',['./main',*args],expected=1)
for which in range(2):
    for k,bad in enumerate(['0','-1','','+1',' 1','1x','abc','2147483648','999999999999999999999999']):
        args=['257','2'];args[which]=bad;run(f'cli-{which}-{k}',['./main',*args],expected=1)
flags=['g++','-std=c++17','-Wall','-fwrapv','-fno-tree-vectorize','-fno-tree-slp-vectorize']
san=['-O1','-g','-fsanitize=address,undefined,float-cast-overflow','-fno-omit-frame-pointer','-fno-pie','-no-pie']
env={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
renames=['-Dmain=source_unused_main']+[f'-D{prefix}_{kind}=source_{prefix}_{kind}' for prefix in ['compute','reference'] for kind in ['f','i','s']]
run('san-driver-build',flags+san+['-DATAN2_DRIVER_ONLY','-c','main.cpp','-o',logs/'driver-san.o'])
run('san-kernels-build',flags+san+['-DATAN2_KERNEL_ONLY','-c','main.cpp','-o',logs/'kernels-san.o'])
run('san-main-build',flags+san+[logs/'driver-san.o',logs/'kernels-san.o','-o',logs/'main-san'])
run('san-source-build',flags+san+['-Wno-unknown-pragmas',*renames,'-c','../atan2-omp/main.cpp','-o',logs/'source-san.o'])
run('san-accuracy-build',flags+san+['check/accuracy.cpp',logs/'source-san.o','-o',logs/'accuracy-san'])
run('san-fixtures',[logs/'accuracy-san','--fixtures'],env=env)
states=logs/'san-state';states.mkdir(exist_ok=True)
run('san-native',[logs/'main-san','257','3'],env=dict(env,ATAN2_STATE_DIR=str(states)))
run('san-validation',[logs/'accuracy-san',states,'257','3'],env=env)
run('fault-build',flags+san+[logs/'driver-san.o',logs/'kernels-san.o','check/faults.cpp','-Wl,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-o',logs/'main-fault'])
for k in range(1,9):run(f'allocation-{k}',[logs/'main-fault','17','2'],expected=1,env=dict(env,ATAN2_FAIL_ALLOC=str(k)))
for name,path in [('missing',str(logs/'no-such-dir')),('long','x'*4095)]:
    run('io-'+name,[logs/'main-san','17','2'],expected=1,env=dict(env,ATAN2_STATE_DIR=path))
for fault in ['WRITE','CLOSE']:
    run('io-'+fault.lower(),[logs/'main-fault','17','2'],expected=1,env=dict(env,ATAN2_STATE_DIR=str(states),**{'ATAN2_FAIL_'+fault:'1'}))
full=logs/'full-device';full.mkdir(exist_ok=True)
if not (full/'state.bin').is_symlink():(full/'state.bin').symlink_to('/dev/full')
run('io-full-device',[logs/'main-san','17','2'],expected=1,env=dict(env,ATAN2_STATE_DIR=str(full)))
run('cmake-configure',['cmake','-S',src,'-B',logs/'cmake','-DCMAKE_BUILD_TYPE=Release'])
run('cmake-build',['cmake','--build',logs/'cmake','-j1'])
run('cmake-ctest',['ctest','--test-dir',logs/'cmake','--output-on-failure'])
cmstates=logs/'cmake-state';cmstates.mkdir(exist_ok=True)
run('cmake-native',[logs/'cmake/main','513','3'],env={'ATAN2_STATE_DIR':str(cmstates)})
run('cmake-validation',[logs/'cmake/accuracy',cmstates,'513','3'])
for name,offset in [('header',0),('rng',24),('float',24+8*513),('int',24+12*513),('short',24+16*513),('ref-float',24+18*513),('trailing',None),('truncated',None)]:
    bad=logs/('bad-'+name);bad.mkdir(exist_ok=True);data=bytearray((cmstates/'state.bin').read_bytes())
    if name=='trailing':data+=b'X'
    elif name=='truncated':data=data[:-1]
    else:data[offset]^=1
    (bad/'state.bin').write_bytes(data)
    run('reject-'+name,[logs/'cmake/accuracy',bad,'513','3'],expected=1)
print(json.dumps(dict(status='PASS',gates=len(events),full_standard_launched=False)))

#!/usr/bin/env python3
"""Host prerequisites; never launches full original 8388608/100 standard."""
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
    if p.returncode!=expected:raise RuntimeError(f'{name}: actual{p.returncode}, expected{expected}; see {logs}')
baseline=logs/'baseline-source';baseline.mkdir(exist_ok=True)
(baseline/'CMakeLists.txt').write_bytes(subprocess.run(['git','show','HEAD:src/bsearch-serial/CMakeLists.txt'],cwd=src,capture_output=True,check=True).stdout)
run('baseline-cmake-B1',['cmake','-S',baseline,'-B',logs/'baseline-build'],expected=1)
run('make-clean',['make','clean']);run('make-build',['make','main','accuracy']);run('fixtures',['./accuracy','--fixtures'])
for k,args in enumerate([[],['17'],['17','2','3']]):run(f'arity-{k}',['./main',*args],expected=1)
for which in range(2):
    for k,bad in enumerate(['0','-1','','+1',' 1','1x','abc','2147483648','999999999999999999999999']):
        args=['17','2'];args[which]=bad;run(f'cli-{which}-{k}',['./main',*args],expected=1)
run('cli-too-small',['./main','1','2'],expected=1);run('cli-query-int-overflow',['./main','1073741824','2'],expected=1)
for k in range(5):run(f'kernel-guard-{k}',['./accuracy','--guard',str(k)],expected=1)
flags=['g++','-std=c++17','-Wall','-DDEBUG','-fno-tree-vectorize','-fno-tree-slp-vectorize']
san=['-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
env={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
run('san-main-build',flags+san+['main.cpp','kernels.cpp','-o',logs/'main-san'])
run('san-accuracy-build',flags+san+['check/accuracy.cpp','kernels.cpp','-o',logs/'accuracy-san'])
run('san-fixtures',[logs/'accuracy-san','--fixtures'],env=env)
states=logs/'san-state';states.mkdir(exist_ok=True)
run('san-native',[logs/'main-san','257','3'],env=dict(env,BSEARCH_STATE_DIR=str(states)))
run('san-validation',[logs/'accuracy-san',states,'257','3','4'],env=env)
run('san-double-build',flags+san+['-DReal_t=double','main.cpp','kernels.cpp','-o',logs/'main-double-san'])
double_state=logs/'double-state';double_state.mkdir(exist_ok=True)
run('san-double-native',[logs/'main-double-san','129','3'],env=dict(env,BSEARCH_STATE_DIR=str(double_state)))
run('san-double-validation',[logs/'accuracy-san',double_state,'129','3','8'],env=env)
run('fault-build',flags+san+['main.cpp','kernels.cpp','check/faults.cpp','-Wl,--wrap=posix_memalign,--wrap=fwrite,--wrap=fclose','-o',logs/'main-fault'])
for k in range(1,4):run(f'aligned-allocation-{k}',[logs/'main-fault','17','2'],expected=1,env=dict(env,BSEARCH_FAIL_ALLOC=str(k)))
for label,path in [('missing',str(logs/'no-such-dir')),('long','x'*4095)]:
    run('io-'+label,[logs/'main-san','17','2'],expected=1,env=dict(env,BSEARCH_STATE_DIR=path))
for fault in ['WRITE','CLOSE']:
    run('io-'+fault.lower(),[logs/'main-fault','17','2'],expected=1,env=dict(env,BSEARCH_STATE_DIR=str(states),**{'BSEARCH_FAIL_'+fault:'1'}))
full=logs/'full-device';full.mkdir(exist_ok=True)
for phase in range(6):
    p=full/f'state-{phase}.bin'
    if not p.is_symlink():p.symlink_to('/dev/full')
run('io-full-device',[logs/'main-san','17','2'],expected=1,env=dict(env,BSEARCH_STATE_DIR=str(full)))
run('cmake-configure',['cmake','-S',src,'-B',logs/'cmake','-DCMAKE_BUILD_TYPE=Release'])
run('cmake-build',['cmake','--build',logs/'cmake','-j1'])
run('cmake-ctest',['ctest','--test-dir',logs/'cmake','--output-on-failure'])
cmstate=logs/'cmake-state';cmstate.mkdir(exist_ok=True)
run('cmake-native',[logs/'cmake/main','513','3'],env={'BSEARCH_STATE_DIR':str(cmstate)})
run('cmake-validation',[logs/'cmake/accuracy',cmstate,'513','3','4'])
# Preserve source metadata's smaller query as an additional gate, not a
# substitute for original full Make contract. Still bounded and fast.
metadata=logs/'metadata-state';metadata.mkdir(exist_ok=True)
run('metadata-native',['./main','16384','1'],env={'BSEARCH_STATE_DIR':str(metadata)})
run('metadata-validation',['./accuracy',metadata,'16384','1','4'])
for label,phase,offset in [('schema',1,0),('a',0,64),('rng',0,64+513*4),('bs1',1,64),('bs2',2,64),('bs3',3,64),('bs4',4,64),('clear',5,64),('trailing',1,None),('truncated',1,None)]:
    bad=logs/('bad-'+label)
    if not bad.exists():shutil.copytree(cmstate,bad)
    p=bad/f'state-{phase}.bin';data=bytearray(p.read_bytes())
    if label=='trailing':data+=b'X'
    elif label=='truncated':data=data[:-1]
    else:data[offset]^=1
    p.write_bytes(data);run('reject-'+label,[logs/'cmake/accuracy',bad,'513','3','4'],expected=1)
print(json.dumps(dict(status='PASS',gates=len(events),original_standard_launched=False)))

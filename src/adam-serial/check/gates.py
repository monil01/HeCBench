#!/usr/bin/env python3
"""Focused gates; does not launch the original full 10000/200/100 standard."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

src=Path(__file__).resolve().parents[1]
logs=Path(sys.argv[1]).resolve()
logs.mkdir(parents=True,exist_ok=True)
events=[]
def run(name,args,expected=0,env=None):
    with (logs/(name+'.log')).open('wb') as f:
        job=subprocess.run([str(a) for a in args],cwd=src,env=dict(os.environ,**(env or {})),stdout=f,stderr=subprocess.STDOUT)
    (logs/(name+'.exit')).write_text(str(job.returncode)+'\n')
    events.append(dict(name=name,args=[str(a) for a in args],exit=job.returncode,expected=expected))
    (logs/'events.json').write_text(json.dumps(events,indent=2)+'\n')
    if job.returncode!=expected:raise RuntimeError(f'{name}: exit {job.returncode} expected {expected}, see {logs}')

# Retain actual failing baseline configure, with original tracked text only.
baseline=logs/'baseline-source';baseline.mkdir(exist_ok=True)
original=subprocess.run(['git','show','HEAD:src/adam-serial/CMakeLists.txt'],cwd=src,capture_output=True,check=True).stdout
(baseline/'CMakeLists.txt').write_bytes(original)
run('baseline-cmake-B1',['cmake','-S',baseline,'-B',logs/'baseline-build'],expected=1)
run('make-clean',['make','clean'])
run('make-build',['make','main','accuracy'])
run('fixtures',['./accuracy','--fixtures'])
for index,args in enumerate([[],['1'],['1','2'],['1','2','3','4']]):
    run(f'cli-arity-{index}',['./main',*args],expected=1)
for which in range(3):
    for index,bad in enumerate(['0','-1','','abc','1x','+1',' 1','2147483647','2147483648','999999999999999999999999']):
        args=['17','11','2'];args[which]=bad
        run(f'cli-{which}-{index}',['./main',*args],expected=1)
flags=['g++','-std=c++17','-Wall','-I../adam-cuda','-fno-tree-vectorize','-fno-tree-slp-vectorize']
san=['-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
envsan={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
run('san-build',flags+san+['main.cpp','-o',logs/'main-san'])
run('san-accuracy-build',flags+san+['check/accuracy.cpp','-o',logs/'accuracy-san'])
run('san-fixtures',[logs/'accuracy-san','--fixtures'],env=envsan)
states=logs/'san-state';states.mkdir(exist_ok=True)
run('san-native',[logs/'main-san','257','17','3'],env=dict(envsan,ADAM_STATE_DIR=str(states)))
run('san-validation',[logs/'accuracy-san',states,'257','17','3'],env=envsan)
run('fault-build',flags+san+['main.cpp','check/faults.cpp','-Wl,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-o',logs/'main-fault'])
for count in range(1,8):
    run(f'allocation-{count}',[logs/'main-fault','17','11','2'],expected=1,env=dict(envsan,ADAM_FAIL_ALLOC=str(count)))
for name,path in [('missing',str(logs/'no-such-directory')),('long','x'*4095)]:
    run('io-'+name,[logs/'main-san','17','11','2'],expected=1,env=dict(envsan,ADAM_STATE_DIR=path))
for fault in ['WRITE','CLOSE']:
    run('io-'+fault.lower(),[logs/'main-fault','17','11','2'],expected=1,
        env=dict(envsan,ADAM_STATE_DIR=str(states),**{'ADAM_FAIL_'+fault:'1'}))
full=logs/'device-full';full.mkdir(exist_ok=True)
for phase in range(3):
    path=full/f'state-{phase}.bin'
    if not path.is_symlink():path.symlink_to('/dev/full')
run('io-device-full',[logs/'main-san','17','11','2'],expected=1,env=dict(envsan,ADAM_STATE_DIR=str(full)))
run('cmake-configure',['cmake','-S',src,'-B',logs/'cmake','-DCMAKE_BUILD_TYPE=Release'])
run('cmake-build',['cmake','--build',logs/'cmake','-j1'])
run('cmake-ctest',['ctest','--test-dir',logs/'cmake','--output-on-failure'])
cmstates=logs/'cmake-state';cmstates.mkdir(exist_ok=True)
run('cmake-native',[logs/'cmake/main','273','200','3'],env={'ADAM_STATE_DIR':str(cmstates)})
run('cmake-validation',[logs/'cmake/accuracy',cmstates,'273','200','3'])
for name,phase,offset in [('header',1,0),('input-rng',0,28),('moment',1,28),('parameter',1,28+3*273*4),('reference',2,28+4*273*4),('trailing',1,None),('truncated',1,None)]:
    bad=logs/('bad-'+name);bad.mkdir(exist_ok=True)
    for state in range(3):shutil.copyfile(cmstates/f'state-{state}.bin',bad/f'state-{state}.bin')
    path=bad/f'state-{phase}.bin';data=bytearray(path.read_bytes())
    if name=='trailing':data+=b'X'
    elif name=='truncated':data=data[:-1]
    else:data[offset]^=1
    path.write_bytes(data)
    run('reject-'+name,[logs/'cmake/accuracy',bad,'273','200','3'],expected=1)
print(json.dumps(dict(status='PASS',gates=len(events),full_standard_launched=False)))

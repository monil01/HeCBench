#!/usr/bin/env python3
"""One-shot managed foreground original run plus actual post-run verification.

Run with no args to launch ONCE. --verify verifies existing receipts and bytes,
never launches/rebuilds the benchmark. This script is not a daemon/detached job.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from validate import validate, SIZES

SRC=Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/aligned-types-serial'
CAPTURE=LOG/'standard-capture'

def save(name,value):
    (LOG/name).write_text(json.dumps(value,indent=2)+'\n')

def freeze_files():
    files=[]
    for p in sorted(SRC.rglob('*')):
        if p.is_file() and '__pycache__' not in str(p) and '.pyc' not in p.suffix:
            files.append(p)
    files += [ROOT/'src/aligned-types-omp/main.cpp',ROOT/'src/aligned-types-omp/Makefile',
              ROOT/'src/aligned-types-cuda/main.cu',ROOT/'src/aligned-types-cuda/Makefile',
              LOG/'source-control.cpp',LOG/'source-control',LOG/'accuracy',LOG/'accuracy-san',
              LOG/'cmake/aligned-types-serial']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def verify_freeze():
    before=json.loads((LOG/'freeze-before.json').read_text())
    after={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in before}
    changed=[p for p in before if before[p]!=after[p]]
    save('freeze-after.json',dict(status='PASS' if not changed else 'FAIL',files=after,changed=changed))
    (LOG/'freeze-after.exit').write_text('1\n' if changed else '0\n')
    assert not changed, f'frozen file changes: {changed}'

def verify():
    assert (LOG/'standard.exit').read_text().strip()=='0', 'native not exit 0'
    assert (LOG/'source-control-standard.exit').read_text().strip()=='0', 'source comparison not exit 0'
    assert json.loads((LOG/'gates.json').read_text())['status']=='PASS'
    for name in ['standard.log','source-control-standard.log']:
        text=(LOG/name).read_text()
        assert text.count('\tTEST PASS')==13 and 'TEST FAIL' not in text, name
        assert '[alignedTypes] -> Test Results: 0 Failures' in text and 'Test passed' in text, name
    verify_freeze()
    result=validate(CAPTURE)
    result.update(native_exit=0,source_cpu_exit=0,source_cpu_comparison='all 649,998,336 actual output raw bytes identical, including observed compiler padding',
                  work=dict(argv=[],memory_size=49999872,iterations_per_family=1000,
                            families=13,physical_kernel_calls=13000,
                            typed_element_assignments=sum(49999872//s for s in SIZES)*1000),
                  source_padding_limitation='raw padding agrees on this pinned host/compiler; not a cross-platform/GPU semantic guarantee')
    save('standard-validation.json',result)
    (LOG/'standard-validation.exit').write_text('0\n')
    manifest=json.loads((LOG/'manifest.json').read_text())
    manifest.update(final_status='standard-pass',actual_standard_exit=0,
                    standard_runtime_s=float((LOG/'standard-runtime-seconds').read_text()),
                    validation=str((LOG/'standard-validation.json').relative_to(ROOT)),
                    frozen_hashes='PASS',actual_source_cpu='PASS',independent_actual_bytes='PASS')
    save('manifest.json',manifest)
    print('Original full native/source CPU/independent whole bytes/frozen hashes PASS',flush=True)

def child(name,command,env):
    start=time.time()
    (LOG/(name+'.start-epoch')).write_text(str(start)+'\n')
    with (LOG/(name+'.log')).open('w') as out:
        proc=subprocess.Popen(command,cwd=SRC,env=env,stdout=out,stderr=subprocess.STDOUT)
        (LOG/(name+'.pid')).write_text(str(proc.pid)+'\n')
        print(f'{name}: managed child PID {proc.pid}',flush=True)
        rc=proc.wait()
    (LOG/(name+'.exit')).write_text(str(rc)+'\n')
    (LOG/(name+'.end-epoch')).write_text(str(time.time())+'\n')
    (LOG/(name+'-runtime-seconds')).write_text(str(time.time()-start)+'\n')
    assert rc==0, f'{name} exit {rc}'

def main():
    if sys.argv[1:]==['--verify']:
        verify(); return
    assert not sys.argv[1:], 'Only optional --verify is supported'
    assert json.loads((LOG/'gates.json').read_text())['status']=='PASS'
    assert (LOG/'prerequisites.exit').read_text().strip()=='0'
    # Exclusive one-shot token, never delete/reuse to silently duplicate a job.
    with (LOG/'standard.started').open('x') as f:
        f.write(f'runner_pid={os.getpid()} start_epoch={time.time()}\n')
    CAPTURE.mkdir(exist_ok=False)
    frozen=freeze_files(); save('freeze-before.json',frozen)
    (LOG/'freeze-before.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in frozen.items()))
    env=dict(os.environ,ALIGNED_TYPES_CAPTURE=str(CAPTURE))
    child('standard',['/usr/bin/time','-v','-o',str(LOG/'standard.time'),'make','run'],env)
    env=dict(os.environ,ALIGNED_TYPES_REFERENCE_CAPTURE=str(CAPTURE))
    child('source-control-standard',[str(LOG/'source-control')],env)
    verify()

if __name__=='__main__':
    try:
        main()
    except BaseException:
        (LOG/'standard-validation.exit').write_text('1\n')
        with (LOG/'standard-validation-failure.log').open('a') as f: traceback.print_exc(file=f)
        raise

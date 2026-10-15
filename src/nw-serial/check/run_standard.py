#!/usr/bin/env python3
"""Managed foreground ONE original standard, then genuine full verification."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

SRC=Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/nw-serial'
CAPTURE=LOG/'standard-capture'

def save(name,value):
    (LOG/name).write_text(json.dumps(value,indent=2)+'\n')

def freeze():
    files=[p for p in SRC.rglob('*') if p.is_file() and '__pycache__' not in str(p) and
           (p.suffix in ['.cpp','.h','.py','.o'] or p.name in ['.gitignore','Makefile','CMakeLists.txt','README.md','main'])]
    files += [ROOT/'src/nw-omp/nw.cpp',ROOT/'src/nw-cuda/nw.cu',ROOT/'src/nw-cuda/reference.h',
              ROOT/'src/nw-omp/Makefile',ROOT/'src/nw-cuda/Makefile',LOG/'actual',LOG/'accuracy',
              LOG/'accuracy-san',LOG/'cmake/nw-serial',LOG/'cmake-no-trace/nw-serial']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}

def check_freeze():
    before=json.loads((LOG/'freeze-before.json').read_text())
    after={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in before}
    changed=[p for p in before if before[p]!=after[p]]
    save('freeze-after.json',dict(status='PASS' if not changed else 'FAIL',changed=changed,files=after))
    (LOG/'freeze-after.exit').write_text('1\n' if changed else '0\n')
    assert not changed,f'Frozen file changes: {changed}'

def verify():
    assert (LOG/'standard.exit').read_text().strip()=='0','Original native not actual exit0'
    text=(LOG/'standard.log').read_text()
    assert text.splitlines().count('PASS')==1 and 'FAIL' not in text.splitlines(),'Original source CPU full memcmp did not PASS'
    timing=re.findall(r'Total kernel execution time: ([0-9.eE+\-]+) \(s\)',text)
    assert len(timing)==1 and float(timing[0])>0,'Original timing shape'
    check_freeze()
    start=time.time()
    with (LOG/'source-math.log').open('w') as out:
        proc=subprocess.Popen([str(LOG/'actual'),str(CAPTURE),str(LOG/'standard-result.txt')],
                              cwd=SRC,stdout=out,stderr=subprocess.STDOUT)
        (LOG/'source-math.pid').write_text(str(proc.pid)+'\n')
        rc=proc.wait()
    (LOG/'source-math.exit').write_text(str(rc)+'\n')
    (LOG/'source-math-runtime-seconds').write_text(str(time.time()-start)+'\n')
    assert rc==0,'Independent full actual numerical/trace validation failed; see source-math.log'
    result=json.loads((LOG/'source-math.log').read_text())
    assert result['status']=='PASS' and result['dimension']==16384 and result['penalty']==10
    assert result['timed_repeats']==100 and result['warmups']==100
    assert result['full_cells_checked']==268468225 and result['full_scores_checked']==268435456
    assert result['RNG_draws_checked']==32768
    files=[]
    for path in sorted(CAPTURE.iterdir()):
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1048576),b''): digest.update(chunk)
        files.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=digest.hexdigest()))
    assert sum(p['bytes'] for p in files)==1342603293,'Whole capture format/bytecount'
    check_freeze()
    result.update(native_exit=0,original_source_cpu_full_memcmp='PASS: all 268468225 actual int32 cells',
                  source_math_exit=0,frozen_hashes='PASS',capture_files=files,
                  capture_bytes=sum(p['bytes'] for p in files),
                  work=dict(argv=[16384,10,100],physical_passes=200,stage_calls=409400,
                            logical_tiles=209715200,DP_cell_updates=53687091200),
                  traceback_policy='P1 zero-defined unused score borders; literal source legacy ties/start retained, invalid moves rejected; independent proper optimal trace checked separately')
    save('standard-validation.json',result)
    (LOG/'standard-validation.exit').write_text('0\n')
    manifest=json.loads((LOG/'manifest.json').read_text())
    manifest.update(final_status='standard-pass',actual_standard_exit=0,
                    standard_runtime_s=float((LOG/'standard-runtime-seconds').read_text()),
                    source_cpu='PASS: original nw_host full actual memcmp',
                    independent_accuracy='PASS: every actual score/cost/RNG symbol and legacy/optimal traces',
                    validation=str((LOG/'standard-validation.json').relative_to(ROOT)),
                    source_legacy_non_Bellman_steps=result['legacy_non_Bellman_steps'],
                    freeze_exit=0,standard_validation_exit=0,unresolved_gates=[])
    save('manifest.json',manifest)
    print('NW full ORIGINAL16384/10/100 native/sourceCPU/independent math/frozen hashes PASS',flush=True)

def record_processes(time_pid):
    # Read only this runner's own process tree. No attaching/signals/other jobs.
    for _ in range(200):
        records=[]; pending=[time_pid]
        while pending:
            pid=pending.pop()
            try:
                command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
                children=Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
            except FileNotFoundError: continue
            records.append(dict(pid=pid,command=command)); pending.extend(map(int,children))
        if any(r['command'].startswith('./main ') for r in records):
            save('standard-processes.json',dict(runner_pid=os.getpid(),processes=records))
            print('Original standard processes: '+json.dumps(records),flush=True)
            return
        time.sleep(.01)

def main():
    if sys.argv[1:]==['--verify']:
        verify(); return
    assert not sys.argv[1:],'Only optional --verify accepted'
    assert json.loads((LOG/'gates.json').read_text())['status']=='PASS'
    assert (LOG/'prerequisites.exit').read_text().strip()=='0'
    with (LOG/'standard.started').open('x') as f:
        f.write(f'runner_pid={os.getpid()} start_epoch={time.time()}\n')
    CAPTURE.mkdir(exist_ok=False)
    before=freeze(); save('freeze-before.json',before)
    (LOG/'freeze-before.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in before.items()))
    start=time.time(); (LOG/'standard.start-epoch').write_text(str(start)+'\n')
    with (LOG/'standard.log').open('w') as out:
        proc=subprocess.Popen(['/usr/bin/time','-v','-o',str(LOG/'standard.time'),'make','run'],
                              cwd=SRC,env=dict(os.environ,NW_CAPTURE=str(CAPTURE)),
                              stdout=out,stderr=subprocess.STDOUT)
        (LOG/'standard.pid').write_text(str(proc.pid)+'\n')
        record_processes(proc.pid)
        rc=proc.wait()
    (LOG/'standard.exit').write_text(str(rc)+'\n')
    (LOG/'standard.end-epoch').write_text(str(time.time())+'\n')
    (LOG/'standard-runtime-seconds').write_text(str(time.time()-start)+'\n')
    assert rc==0,f'Original native actual exit {rc}, see standard.log/time'
    shutil.copy2(SRC/'result.txt',LOG/'standard-result.txt')
    verify()

if __name__=='__main__':
    try:
        main()
    except BaseException:
        (LOG/'standard-validation.exit').write_text('1\n')
        with (LOG/'standard-validation-failure.log').open('a') as out: traceback.print_exc(file=out)
        raise

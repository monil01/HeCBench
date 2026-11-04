#!/usr/bin/env python3
"""One managed original trajectory plus automatic whole-state verification."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

SRC=Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/lif-serial'
CAPTURE=LOG/'standard-capture'

def save(name,value):
    (LOG/name).write_text(json.dumps(value,indent=2)+'\n')

def event(message):
    print(message,flush=True)
    with (LOG/'runner-events.log').open('a') as f: f.write(f'{time.time()}: {message}\n')

def freeze():
    files=[p for p in SRC.rglob('*') if p.is_file() and '__pycache__' not in str(p) and
           (p.suffix in ['.cpp','.h','.py','.o'] or p.name in ['main','.gitignore','Makefile','CMakeLists.txt','README.md'])]
    files += [ROOT/'src/lif-omp/main.cpp',ROOT/'src/lif-cuda/main.cu',ROOT/'src/lif-cuda/reference.h',
              ROOT/'src/lif-omp/Makefile',ROOT/'src/lif-cuda/Makefile',LOG/'accuracy',LOG/'accuracy-san',
              LOG/'actual',LOG/'cmake/lif-serial']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}

def check_freeze():
    before=json.loads((LOG/'freeze-before.json').read_text())
    after={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in before}
    changed=[p for p in before if before[p]!=after[p]]
    save('freeze-after.json',dict(status='PASS' if not changed else 'FAIL',changed=changed,files=after))
    (LOG/'freeze-after.exit').write_text('1\n' if changed else '0\n')
    assert not changed,f'Frozen source/binary/reference changes: {changed}'

def verify():
    assert (LOG/'standard.exit').read_text().strip()=='0','Original native did not actually exit0'
    text=(LOG/'standard.log').read_text()
    assert text.splitlines().count('PASS')==1 and 'FAIL' not in text.splitlines(),'Original native predicate notPASS'
    timings=re.findall(r'Average kernel execution time: ([0-9.eE+\-]+) \(us\)',text)
    assert len(timings)==1 and float(timings[0])>0
    counts=re.findall(r'Number of spikes on host and device: (\d+) (\d+)',text)
    assert len(counts)==1
    check_freeze()
    start=time.time(); (LOG/'source-math.start-epoch').write_text(str(start)+'\n')
    with (LOG/'source-math.log').open('w') as out:
        proc=subprocess.Popen([str(LOG/'actual'),str(CAPTURE)],cwd=SRC,stdout=out,stderr=subprocess.STDOUT)
        (LOG/'source-math.pid').write_text(str(proc.pid)+'\n')
        event(f'Full actual original-CPU/prescribed32/analytic model validation PID{proc.pid}; no native rerun')
        rc=proc.wait()
    (LOG/'source-math.exit').write_text(str(rc)+'\n')
    (LOG/'source-math.end-epoch').write_text(str(time.time())+'\n')
    (LOG/'source-math-runtime-seconds').write_text(str(time.time()-start)+'\n')
    assert rc==0,'Full actual source/model validation failed; preserve source-math.log'
    result=json.loads((LOG/'source-math.log').read_text())
    assert result['status']=='PASS' and [result[k] for k in ['neurons_per_item','num_items','num_steps']]==[10000,32,30000]
    assert result['neurons_checked']==320000 and result['final_fields_bitchecked']==960000
    assert result['raw_RNG_draws_checked']==660032
    assert result['all_original_CPU_state_bits_equal'] and result['all_prescribed32_final_state_bits_equal']
    assert [int(v) for v in counts[0]]==[result['final_spikes']]*2
    receipts=[]
    for path in sorted(CAPTURE.iterdir()):
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        receipts.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=digest))
    assert len(receipts)==13 and sum(p['bytes'] for p in receipts)==10320152
    check_freeze()
    result.update(native_exit=0,source_math_exit=0,frozen_hashes='PASS',capture_bytes=10320152,capture_files=receipts,
                  work=dict(argv=[10000,32,30000],warmups=0,physical_step_calls=30000,neuron_updates=9600000000,
                            original_reference_neuron_updates=9600000000),
                  capture_scope='all initial/static/final fields and CPU final fields; not a whole-history recording',
                  mathematical_tiers='original-CPU bit fidelity + explicit prescribed32 full trajectories; independent analytic controlled fixtures and complete real-model error/event quantification',
                  physical_model_qualification='source FP32 event/clock/reset conditioning differs from exact-real flow; discrepancies reported, no native tolerance/model/precision changes')
    save('standard-validation.json',result)
    (LOG/'standard-validation.exit').write_text('0\n')
    manifest=json.loads((LOG/'manifest.json').read_text())
    manifest.update(final_status='standard-pass-source-faithful-analytic-accuracy-qualified',
                    actual_standard_exit=0,standard_runtime_s=float((LOG/'standard-runtime-seconds').read_text()),
                    source_cpu='PASS: all960000 actual final fields bit-exact against full original trajectory',
                    prescribed32='PASS: full actual trajectory prescription matches all final bits',
                    independent_math='controlled analytic recurrence/gate/event fixtures PASS; complete actual true-flow discrepancies quantified, NOT claimed exact-real agreement',
                    source_math_exit=0,standard_validation_exit=0,freeze_exit=0,
                    actual_analytic_report={k:result[k] for k in ['predicted32_total_events','real_analytic_total_events',
                      'analytic_vs_FP32_event_branch_differences','analytic_vs_FP32_final_spike_disagreements',
                      'source_model_nonfinite_intermediate_states','max_final_voltage_error_vs_real','max_final_reftime_error_vs_real']},
                    validation=str((LOG/'standard-validation.json').relative_to(ROOT)),unresolved_gates=[])
    save('manifest.json',manifest)
    event('LIF ORIGINAL10000/32/30000 native/sourceCPU/prescribed32/frozenhashes PASS; analytic model differences QUALIFIED in report')

def record_processes(time_pid):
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
            event('Managed original processes: '+json.dumps(records)); return
        time.sleep(.01)

def main():
    if sys.argv[1:]==['--verify']:
        verify(); return
    assert not sys.argv[1:],'Only optional --verify supported'
    assert (LOG/'prerequisites.exit').read_text().strip()=='0'
    assert json.loads((LOG/'gates.json').read_text())['status']=='PASS'
    with (LOG/'standard.started').open('x') as f: f.write(f'runner_pid={os.getpid()} start_epoch={time.time()}\n')
    CAPTURE.mkdir(exist_ok=False)
    before=freeze(); save('freeze-before.json',before)
    (LOG/'freeze-before.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in before.items()))
    start=time.time(); (LOG/'standard.start-epoch').write_text(str(start)+'\n')
    with (LOG/'standard.log').open('w') as out:
        proc=subprocess.Popen(['/usr/bin/time','-v','-o',str(LOG/'standard.time'),'make','run'],
                              cwd=SRC,env=dict(os.environ,LIF_CAPTURE=str(CAPTURE)),stdout=out,stderr=subprocess.STDOUT)
        (LOG/'standard.pid').write_text(str(proc.pid)+'\n'); record_processes(proc.pid); rc=proc.wait()
    (LOG/'standard.exit').write_text(str(rc)+'\n')
    (LOG/'standard.end-epoch').write_text(str(time.time())+'\n')
    (LOG/'standard-runtime-seconds').write_text(str(time.time()-start)+'\n')
    event(f'Original native actual exit{rc}; wall{time.time()-start:.6f}s')
    assert rc==0,'Original native nonzero; preserve standard.log/time/exit'
    verify()

if __name__=='__main__':
    if not sys.argv[1:] and (LOG/'standard.started').exists(): sys.exit('Refusing duplicate original; inspect standard.started')
    if sys.argv[1:]==['--verify'] and (not (LOG/'standard.exit').exists() or (LOG/'standard.exit').read_text().strip()!='0'):
        sys.exit('Original native not actualexit0; no validation receipts changed')
    try:
        main()
    except FileExistsError:
        sys.exit('Existing exclusive target: preserve prior evidence, no duplicate run')
    except BaseException:
        (LOG/'standard-validation.exit').write_text('1\n')
        with (LOG/'standard-validation-failure.log').open('a') as out: traceback.print_exc(file=out)
        raise

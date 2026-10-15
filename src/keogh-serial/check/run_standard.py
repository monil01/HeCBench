#!/usr/bin/env python3
"""One original foreground standard; automatic independent complete validation."""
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
LOG=ROOT/'.porting-state/porting_logs/keogh-serial'
CAPTURE=LOG/'standard-capture'

def save(name,obj):
    (LOG/name).write_text(json.dumps(obj,indent=2)+'\n')

def event(message):
    print(message,flush=True)
    with (LOG/'runner-events.log').open('a') as f: f.write(f'{time.time()}: {message}\n')

def freeze():
    files=[p for p in SRC.rglob('*') if p.is_file() and '__pycache__' not in str(p) and
           (p.suffix in ['.cpp','.h','.py','.o'] or p.name in ['main','.gitignore','Makefile','CMakeLists.txt','README.md'])]
    files += [ROOT/'src/keogh-omp/main.cpp',ROOT/'src/keogh-cuda/main.cu',ROOT/'src/keogh-cuda/reference.h',
              ROOT/'src/keogh-omp/Makefile',ROOT/'src/keogh-cuda/Makefile',
              LOG/'actual',LOG/'accuracy',LOG/'accuracy-san',LOG/'cmake/keogh-serial']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}

def check_freeze():
    before=json.loads((LOG/'freeze-before.json').read_text())
    after={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in before}
    changed=[p for p in before if before[p]!=after[p]]
    save('freeze-after.json',dict(status='PASS' if not changed else 'FAIL',changed=changed,files=after))
    (LOG/'freeze-after.exit').write_text('1\n' if changed else '0\n')
    assert not changed,f'Frozen source/binary/reference changes: {changed}'

def verify():
    assert (LOG/'standard.exit').read_text().strip()=='0','Original standard did not actually exit0'
    text=(LOG/'standard.log').read_text()
    assert text.splitlines().count('PASS')==1 and 'FAIL' not in text.splitlines(),'Original native source CPU check not PASS'
    assert 'Query length = 256\n' in text and 'Subject length = 20000000\n' in text
    times=re.findall(r'Average kernel execution time: ([0-9.eE+\-]+) \(s\)',text)
    assert len(times)==1 and float(times[0])>0
    check_freeze()
    start=time.time(); (LOG/'source-math.start-epoch').write_text(str(start)+'\n')
    with (LOG/'source-math.log').open('w') as out:
        proc=subprocess.Popen([str(LOG/'actual'),str(CAPTURE)],cwd=SRC,stdout=out,stderr=subprocess.STDOUT)
        (LOG/'source-math.pid').write_text(str(proc.pid)+'\n')
        event(f'Independent ALL actual outputs/RNG math started PID{proc.pid}; no native rerun')
        rc=proc.wait()
    (LOG/'source-math.exit').write_text(str(rc)+'\n')
    (LOG/'source-math.end-epoch').write_text(str(time.time())+'\n')
    (LOG/'source-math-runtime-seconds').write_text(str(time.time()-start)+'\n')
    assert rc==0,'Independent full actual source/math verification failed; see source-math.log'
    result=json.loads((LOG/'source-math.log').read_text())
    assert result['status']=='PASS' and [result[k] for k in ['M','N','repeat']]==[256,20000000,100]
    assert result['outputs_checked']==19999745 and result['raw_RNG_draws_checked']==60000002
    assert result['all_source_bits_equal'] and result['source_nonfinite_outputs']==0 and result['source_zero_scales']==0
    receipts=[]
    for path in sorted(CAPTURE.iterdir()):
        digest=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1048576),b''): digest.update(chunk)
        receipts.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=digest.hexdigest()))
    assert len(receipts)==8 and sum(p['bytes'] for p in receipts)==399997980
    check_freeze()
    result.update(native_exit=0,original_source_cpu='PASS: all19999745 actual FP32 results, bit-exact; native1e-2f unchanged',
                  independent_actual_math='PASS: every output re-derived quadratic with certified FP32 rounding bound; real errors quantified separately',
                  capture_bytes=399997980,capture_files=receipts,frozen_hashes='PASS',
                  work=dict(argv=[256,20000000,100],warmups=0,physical_kernel_calls=100,
                            window_terms_per_call=5119934720,physical_window_terms=511993472000),
                  limitation='random possibly inverted source bounds/statistics do not define a query/DTW lower-bound guarantee')
    save('standard-validation.json',result)
    (LOG/'standard-validation.exit').write_text('0\n')
    manifest=json.loads((LOG/'manifest.json').read_text())
    manifest.update(final_status='standard-pass',actual_standard_exit=0,
                    standard_runtime_s=float((LOG/'standard-runtime-seconds').read_text()),
                    source_cpu='PASS: all actual original-reference FP32 results bitwise equal',
                    independent_accuracy='PASS: all actual RNG bits/output quadratic bounds; real math errors quantified',
                    source_math_exit=0,standard_validation_exit=0,freeze_exit=0,
                    validation=str((LOG/'standard-validation.json').relative_to(ROOT)),
                    mathematical_precision_report={k:result[k] for k in ['max_abs_error_vs_real_math','max_relative_error_vs_real_math',
                      'max_forward_bound_utilization','real_math_abs_error_over_native_source_tolerance_count']},
                    source_inverted_coordinates=result['inverted_envelope_coordinates'],unresolved_gates=[])
    save('manifest.json',manifest)
    event('KEOGH ORIGINAL256/20000000/100 actual native/sourceCPU/fullindependentmath/frozenhashes PASS')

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
    assert not sys.argv[1:],'Only optional --verify is supported'
    assert (LOG/'prerequisites.exit').read_text().strip()=='0'
    assert json.loads((LOG/'gates.json').read_text())['status']=='PASS'
    with (LOG/'standard.started').open('x') as f: f.write(f'runner_pid={os.getpid()} start_epoch={time.time()}\n')
    CAPTURE.mkdir(exist_ok=False)
    before=freeze(); save('freeze-before.json',before)
    (LOG/'freeze-before.sha256').write_text(''.join(f'{v}  {k}\n' for k,v in before.items()))
    start=time.time(); (LOG/'standard.start-epoch').write_text(str(start)+'\n')
    with (LOG/'standard.log').open('w') as out:
        proc=subprocess.Popen(['/usr/bin/time','-v','-o',str(LOG/'standard.time'),'make','run'],
                              cwd=SRC,env=dict(os.environ,KEOGH_CAPTURE=str(CAPTURE)),stdout=out,stderr=subprocess.STDOUT)
        (LOG/'standard.pid').write_text(str(proc.pid)+'\n'); record_processes(proc.pid); rc=proc.wait()
    (LOG/'standard.exit').write_text(str(rc)+'\n')
    (LOG/'standard.end-epoch').write_text(str(time.time())+'\n')
    (LOG/'standard-runtime-seconds').write_text(str(time.time()-start)+'\n')
    event(f'Original native actual exit{rc}, wall{time.time()-start:.6f}s')
    assert rc==0,'Original native nonzero; see standard.log/time/exit'
    verify()

if __name__=='__main__':
    # Guard rejections do not clobber receipts of an existing live/completed job.
    if not sys.argv[1:] and (LOG/'standard.started').exists():
        sys.exit('Refusing duplicate original standard: inspect existing standard.started/receipts')
    if sys.argv[1:]==['--verify'] and (not (LOG/'standard.exit').exists() or
                                       (LOG/'standard.exit').read_text().strip()!='0'):
        sys.exit('Original native not actual exit0; no validation receipts changed')
    try:
        main()
    except FileExistsError:
        sys.exit('Exclusive capture/run guard rejected existing target; inspect prior evidence')
    except BaseException:
        (LOG/'standard-validation.exit').write_text('1\n')
        with (LOG/'standard-validation-failure.log').open('a') as out: traceback.print_exc(file=out)
        raise

#!/usr/bin/env python3
"""One-shot original Make standard, durable real exits, frozen-file receipts.

Run only AFTER gates.py; no detached children and no reduced-work option.
The process remains foreground-managed by the caller until all checks finish.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

src = Path(__file__).resolve().parents[1]
root = src.parents[1]
logs = Path(sys.argv[1]).resolve()
assert logs == root/'.porting-state/porting_logs/phmm-serial', 'exclusive owned receipts only'
events = json.loads((logs/'gates-final/gate-events.json').read_text())
assert len(events) == 55 and all(e['exit'] == e['expected'] for e in events), 'prerequisites incomplete'
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name, data):
    (logs/name).write_text(data if isinstance(data, str) else json.dumps(data, indent=2)+'\n')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def stamp(name):
    save(name+'.finished', utc()+'\n')
def code(name, result):
    save(name+'.exit', str(result)+'\n')

# Exclusive-create is deliberately not recoverable as a new run. A failed
# attempt must be reviewed with all existing receipts before any new launch.
with (logs/'standard.started').open('x') as f:
    f.write(utc()+'\n')
save('wrapper.pid', str(os.getpid())+'\n')
start = time.time()
save('standard.start-epoch', str(start)+'\n')
files = [p for p in src.rglob('*') if p.is_file() and
         (p.suffix in ['.cpp','.h','.py'] or p.name in ['Makefile','CMakeLists.txt','README.md','LICENSE','.gitignore','main','accuracy','main.o','kernel.o'])]
for model in ['omp','cuda']:
    files += [p for p in (root/f'src/phmm-{model}').iterdir() if p.is_file()]
frozen = {str(p.relative_to(root)):digest(p) for p in sorted(files)}
save('freeze-before.json', frozen)
save('freeze-before.sha256', ''.join(f'{h}  {p}\n' for p,h in frozen.items()))
save('manifest.json', dict(bench='phmm', target='serial', driver='codex',
    final_status='standard-in-progress', source_reference='omp,cuda',
    command='make -C src/phmm-serial run', wrapper_pid=os.getpid(),
    prerequisites='55 expected-exit gates passed', started=utc(), error_tags=['P1'],
    policy='Original uninitialized B and unwritten e rows zero-defined once; see README/error_02.'))
save('context_checkpoint_inflight.md', '# PHMM frozen original standard in progress\n\n'
     f'Foreground wrapper PID {os.getpid()}; exact command make -C src/phmm-serial run (./main 1000).\n'
     '55 prerequisite expected-exit gates PASS. No duplicate run. Source/control/default binaries frozen\n'
     'in freeze-before.json/sha256. Durable standard.exit and source-math.exit plus\n'
     'standard-validation.exit required before pass. Logs standard.log/time, state standard-state/.\n'
     'Root owns review/commit; all other ports untouched.\n')
state = logs/'standard-state'
state.mkdir()
command = ['/usr/bin/time','-v','-o',str(logs/'standard.time'),'make','-C',str(src),'run']
save('standard.command.json', command)
with (logs/'standard.log').open('wb') as output:
    job = subprocess.Popen(command, cwd=root, stdout=output, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PHMM_STATE_DIR=str(state)))
    save('time-wrapper.pid', str(job.pid)+'\n')
    observed = set()
    with (logs/'process-tree.log').open('w') as tree:
        while job.poll() is None:
            listing = subprocess.run(['ps','-eo','pid,ppid,args'], capture_output=True, text=True, check=True).stdout
            rows = [line.split(None,2) for line in listing.splitlines()[1:]]
            family = {os.getpid()}
            for _ in range(5):
                family.update(int(row[0]) for row in rows if int(row[1]) in family)
            for row in rows:
                if int(row[0]) in family and row[0] not in observed:
                    tree.write(' '.join(row)+'\n');tree.flush();observed.add(row[0])
                    if row[2] == './main 1000':save('native.pid', row[0]+'\n')
            time.sleep(0.01)
    native_exit = job.wait()
code('standard', native_exit);stamp('standard')
save('standard.end-epoch', str(time.time())+'\n')
math_start = time.time()
with (logs/'source-math.log').open('wb') as f:
    math_job = subprocess.run([str(src/'accuracy'),str(state),'1000'], cwd=root, stdout=f, stderr=subprocess.STDOUT)
code('source-math',math_job.returncode);stamp('source-math')
save('source-math.runtime', str(time.time()-math_start)+'\n')
changed = [p for p,h in frozen.items() if not (root/p).is_file() or digest(root/p)!=h]
save('freeze-after.json', dict(unchanged=not changed,changed=changed))
code('freeze-after',int(bool(changed)))
try:
    assert native_exit==0, f'original native exit {native_exit}'
    assert math_job.returncode==0, f'full source/math exit {math_job.returncode}'
    assert not changed, f'changed frozen source/binary {changed}'
    result = json.loads((logs/'source-math.log').read_text())
    assert result['validation']=='PASS' and result['source_cell_calls']==440000
    actual = re.findall(r'^Checksum (\S+)$',(logs/'standard.log').read_text(),re.M)
    assert len(actual)==1 and float(actual[0])==float(format(result['checksum_original_A'],'.6g')), 'original A checksum stdout'
    for phase in [0,1]:assert (state/f'state-{phase}.bin').stat().st_size==97128
    result.update(original_native_exit=0, frozen_files_unchanged=True, original_make_standard=True,
                  standard_log='standard.log', source_math_log='source-math.log',
                  snapshot_sha256={f'state-{i}.bin':digest(state/f'state-{i}.bin') for i in [0,1]})
    save('standard-validation.json',result);code('standard-validation',0)
    status='standard-pass-ready-for-root-review'
except Exception as error:
    save('standard-validation.json',dict(status='FAIL',error=str(error)))
    code('standard-validation',1);status='failed-standard-validation'
stamp('standard-validation')
manifest = json.loads((logs/'manifest.json').read_text())
manifest.update(final_status=status, finished=utc(), wall_time_s=time.time()-start,
                standard_exit=native_exit,source_math_exit=math_job.returncode,
                standard_validation_exit=int((logs/'standard-validation.exit').read_text()),
                freeze_after_exit=int(bool(changed)), source_math_runtime_s=time.time()-math_start,
                notes='Full original 1000 and all440000 source CPU cells, full A/B bit-exact, independent operator and RNG. Explicit P1 zero-init policies; no measured GPU run. Root commits.')
save('manifest.json',manifest)
save('context_checkpoint_inflight.md', '# PHMM standard completed\n\n'
     f'Status: {status}. Actual standard.exit={native_exit}; source-math.exit={math_job.returncode};\n'
     f'standard-validation.exit={manifest["standard_validation_exit"]}; freeze-after.exit={int(bool(changed))}.\n'
     'No full native rerun needed. See manifest.json, standard-validation.json, standard.log/time,\n'
     'source-math.log, freeze-before.json, process-tree.log. Root review/commit only.\n')
print(json.dumps(manifest,indent=2))
sys.exit(0 if status=='standard-pass-ready-for-root-review' else 1)

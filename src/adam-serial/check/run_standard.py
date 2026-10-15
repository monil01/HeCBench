#!/usr/bin/env python3
"""One-shot original native, full source+independent math and durable receipts.

No background/detach, reduced-work argument, or automatic retry. Run gates.py
first; the caller keeps this process foreground-managed to actual completion.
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

src=Path(__file__).resolve().parents[1]
root=src.parents[1]
logs=Path(sys.argv[1]).resolve()
assert logs==root/'.porting-state/porting_logs/adam-serial'
events=json.loads((logs/'gates/events.json').read_text())
assert len(events)==68 and all(e['exit']==e['expected'] for e in events)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,data):
    (logs/name).write_text(data if isinstance(data,str) else json.dumps(data,indent=2)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def exitfile(name,value):save(name+'.exit',str(value)+'\n')
with (logs/'standard.started').open('x') as f:f.write(now()+'\n')
started=time.time()
save('wrapper.pid',str(os.getpid())+'\n')
sources=[p for p in src.rglob('*') if p.is_file() and (p.suffix in ['.cpp','.h','.py'] or p.name in ['main','main.o','accuracy','Makefile','CMakeLists.txt','README.md','LICENSE','.gitignore'])]
sources += [p for model in ['omp','cuda'] for p in (root/f'src/adam-{model}').iterdir() if p.is_file() and p.suffix not in ['.o'] and p.name!='main']
frozen={str(p.relative_to(root)):sha(p) for p in sorted(sources)}
save('freeze-before.json',frozen)
save('freeze-before.sha256',''.join(f'{h}  {p}\n' for p,h in frozen.items()))
manifest=dict(bench='adam',target='serial',driver='codex',source_reference='omp; original CUDA reference.h',
    final_status='source-frozen-standard-in-progress',started=now(),wrapper_pid=os.getpid(),
    command='make -C src/adam-serial run (./main 10000 200 100)',prerequisite_gates=68,
    error_tags=['B1'],notes='CMake host integration repaired; source FP32 arithmetic and original workload unchanged. OMP eps1e-10 retained; CUDA differs. No GPU run claimed.')
save('manifest.json',manifest)
save('context_checkpoint_inflight.md','# ADAM frozen standard active\n\n'
    f'Wrapper PID{os.getpid()}; original make -C src/adam-serial run (./main10000 200 100).\n'
    'All68 prerequisite gates pass; source/control/binary/reference hashes freeze-before.sha256.\n'
    'No duplicate/reduction/cancel. Durable standard.exit then source-math.exit,\n'
    'standard-validation.exit and freeze-after.exit required before pass.\n'
    'Logs standard.log/time/source-math.log; snapshots standard-state phases0/1/2.\n'
    'Root review/commit; no unrelated scope writes.\n')
state=logs/'standard-state';state.mkdir()
native=['/usr/bin/time','-v','-o',str(logs/'standard.time'),'make','-C',str(src),'run']
save('standard.command.json',native)
save('standard.start-epoch',str(time.time())+'\n')
with (logs/'standard.log').open('wb') as output:
    job=subprocess.Popen(native,cwd=root,env=dict(os.environ,ADAM_STATE_DIR=str(state)),stdout=output,stderr=subprocess.STDOUT)
    save('time-wrapper.pid',str(job.pid)+'\n')
    observed=set()
    with (logs/'process-tree.log').open('w') as tree:
        while job.poll() is None:
            listing=subprocess.run(['ps','-eo','pid,ppid,args'],capture_output=True,text=True,check=True).stdout
            rows=[line.split(None,2) for line in listing.splitlines()[1:]]
            family={os.getpid()}
            for _ in range(5):family.update(int(r[0]) for r in rows if int(r[1]) in family)
            for row in rows:
                if int(row[0]) in family and row[0] not in observed:
                    tree.write(' '.join(row)+'\n');tree.flush();observed.add(row[0])
                    if row[2]=='./main 10000 200 100':save('native.pid',row[0]+'\n')
            time.sleep(.2)
    native_exit=job.wait()
exitfile('standard',native_exit);save('standard.finished',now()+'\n');save('standard.end-epoch',str(time.time())+'\n')
math_started=time.time()
save('source-math.started',now()+'\n')
with (logs/'source-math.log').open('wb') as output:
    math_job=subprocess.Popen([str(src/'accuracy'),str(state),'10000','200','100'],cwd=root,stdout=output,stderr=subprocess.STDOUT)
    save('source-math.pid',str(math_job.pid)+'\n')
    math_exit=math_job.wait()
math_time=time.time()-math_started
exitfile('source-math',math_exit);save('source-math.finished',now()+'\n');save('source-math.runtime',str(math_time)+'\n')
changed=[p for p,h in frozen.items() if not (root/p).is_file() or sha(root/p)!=h]
save('freeze-after.json',dict(unchanged=not changed,changed=changed));exitfile('freeze-after',int(bool(changed)))
try:
    assert native_exit==0 and math_exit==0,(native_exit,math_exit)
    assert not changed,changed
    output=(logs/'standard.log').read_text()
    assert re.findall(r'^(PASS|FAIL)$',output,re.M)==['PASS'],'native predicate'
    parsed=json.loads((logs/'source-math.log').read_text())
    assert parsed['validation']=='PASS' and parsed['physical_updates']==200000000
    checksum=re.findall(r'^Checksum: (\S+) (\S+)$',output,re.M)
    assert len(checksum)==1 and all(float(value)==float(format(parsed['checksum_mean'],'.6f')) for value in checksum[0]),'both source checksum means'
    timing=re.findall(r'^Average kernel execution time (\S+) \(ms\)$',output,re.M)
    assert len(timing)==1
    manifest['average_kernel_time_ms']=float(timing[0])
    for phase in range(3):assert (state/f'state-{phase}.bin').stat().st_size==200028
    parsed.update(original_native_exit=0,frozen_hashes_unchanged=True,
      snapshot_sha256={f'state-{i}.bin':sha(state/f'state-{i}.bin') for i in range(3)})
    save('standard-validation.json',parsed);exitfile('standard-validation',0)
    status='standard-pass-ready-for-root-review'
except Exception as error:
    save('standard-validation.json',dict(validation='FAIL',error=str(error)))
    exitfile('standard-validation',1);status='failed-standard-validation'
manifest.update(final_status=status,finished=now(),wall_time_s=time.time()-started,source_math_runtime_s=math_time,
    standard_exit=native_exit,source_math_exit=math_exit,freeze_after_exit=int(bool(changed)),
    standard_validation_exit=int((logs/'standard-validation.exit').read_text()),
    native_pid=int((logs/'native.pid').read_text()) if (logs/'native.pid').exists() else None,
    validation='standard-validation.json',checkpoint='context_checkpoint_complete.md',frozen_hashes='freeze-before.sha256')
save('manifest.json',manifest)
save('context_checkpoint_inflight.md','# ADAM original standard completed\n\n'
     f'{status}; actualstandard.exit={native_exit}, source-math.exit={math_exit}, '
     f'standard-validation.exit={manifest["standard_validation_exit"]}, freeze-after.exit={int(bool(changed))}.\n'
     'See manifest.json/standard-validation.json/standard.log/time/source-math.log/freeze receipts.\n'
     'No duplicate full run. Root review/commit after completed checkpoint.\n')
print(json.dumps(manifest,indent=2))
sys.exit(0 if status=='standard-pass-ready-for-root-review' else 1)

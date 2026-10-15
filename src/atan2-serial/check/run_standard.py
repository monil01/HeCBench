#!/usr/bin/env python3
"""One-shot actual original Make standard and all-field source/truth receipts.

Foreground-managed children only; no detached launch, retry or reduced mode.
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
src=Path(__file__).resolve().parents[1];root=src.parents[1]
logs=Path(sys.argv[1]).resolve();assert logs==root/'.porting-state/porting_logs/atan2-serial'
events=json.loads((logs/'gates/events.json').read_text())
assert len(events)==60 and all(e['exit']==e['expected'] for e in events)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,value):(logs/name).write_text(value if isinstance(value,str) else json.dumps(value,indent=2)+'\n')
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()
def code(name,value):save(name+'.exit',str(value)+'\n')
# Atomic one-shot ownership guard; failures retain receipts, never auto-retry.
with (logs/'standard.started').open('x') as f:f.write(now()+'\n')
started=time.time();save('wrapper.pid',str(os.getpid())+'\n')
files=[p for p in src.rglob('*') if p.is_file() and (p.suffix in ['.cpp','.h','.py','.o'] or p.name in ['main','accuracy','Makefile','CMakeLists.txt','README.md','LICENSE','.gitignore'])]
files += [p for model in ['omp','cuda'] for p in (root/f'src/atan2-{model}').iterdir() if p.is_file() and p.suffix!='.o' and p.name!='main']
frozen={str(p.relative_to(root)):digest(p) for p in sorted(files)}
save('freeze-before.json',frozen);save('freeze-before.sha256',''.join(f'{h}  {p}\n' for p,h in frozen.items()))
manifest=dict(bench='atan2',target='serial',driver='codex',source_reference='omp,cuda',
    final_status='source-frozen-standard-in-progress',command='make -C src/atan2-serial run (./main 10000000 100)',
    started=now(),wrapper_pid=os.getpid(),prerequisite_gates=60,error_tags=['B1','P1'],
    qualifications='Original approximate methods, not libm atan2; true errors quantified separately from unchanged native RMSE. Explicit -fwrapv int32 hardware modulo and GCC low16 short narrowing. Signedzero/range/domain source limits documented. No GPU run claimed.')
save('manifest.json',manifest)
save('context_checkpoint_inflight.md','# ATAN2 source-frozen original standard active\n\n'
    f'WrapperPID{os.getpid()}, foregroundmanaged original make -C src/atan2-serial run\n'
    '(./main10000000 100),100calls/family,3billioncoordinatevisits.60prerequisitesPASS.\n'
    'Source/defaultbinaries/control/reference frozen freeze-before.sha256.\n'
    'No duplicate/reduction/cancel. Await actualstandard.exit then source-math.exit,\n'
    'standard-validation.exit and freeze-after.exit beforepass.\n'
    'Logs standard.log/time/source-math.log; full actualsnapshot standard-state/state.bin.\n'
    'Sourceapproximationerror truth measured separately, not a fake1e-3truthgate.\n'
    'Rootownsreviewcommit, allotherports/nonserial/globaltracking untouched.\n')
state=logs/'standard-state';state.mkdir()
args=['/usr/bin/time','-v','-o',str(logs/'standard.time'),'make','-C',str(src),'run']
save('standard.command.json',args);save('standard.start-epoch',str(time.time())+'\n')
with (logs/'standard.log').open('wb') as output:
    job=subprocess.Popen(args,cwd=root,env=dict(os.environ,ATAN2_STATE_DIR=str(state)),stdout=output,stderr=subprocess.STDOUT)
    save('time-wrapper.pid',str(job.pid)+'\n')
    seen=set()
    with (logs/'process-tree.log').open('w') as tree:
        while job.poll() is None:
            listing=subprocess.run(['ps','-eo','pid,ppid,args'],capture_output=True,text=True,check=True).stdout
            rows=[row.split(None,2) for row in listing.splitlines()[1:]];family={os.getpid()}
            for _ in range(5):family.update(int(row[0]) for row in rows if int(row[1]) in family)
            for row in rows:
                if int(row[0]) in family and row[0] not in seen and not row[2].startswith('ps '):
                    tree.write(' '.join(row)+'\n');tree.flush();seen.add(row[0])
                    if row[2]=='./main 10000000 100':save('native.pid',row[0]+'\n')
            time.sleep(.5)
    native_exit=job.wait()
code('standard',native_exit);save('standard.finished',now()+'\n');save('standard.end-epoch',str(time.time())+'\n')
math_started=time.time();save('source-math.started',now()+'\n')
with (logs/'source-math.log').open('wb') as output:
    math_job=subprocess.Popen([str(src/'accuracy'),str(state),'10000000','100'],cwd=root,stdout=output,stderr=subprocess.STDOUT)
    save('source-math.pid',str(math_job.pid)+'\n');math_exit=math_job.wait()
math_time=time.time()-math_started;code('source-math',math_exit);save('source-math.finished',now()+'\n');save('source-math.runtime',str(math_time)+'\n')
changed=[p for p,h in frozen.items() if not (root/p).is_file() or digest(root/p)!=h]
save('freeze-after.json',dict(unchanged=not changed,changed=changed));code('freeze-after',int(bool(changed)))
try:
    assert native_exit==0 and math_exit==0,(native_exit,math_exit)
    assert not changed,changed
    text=(logs/'standard.log').read_text()
    assert re.findall(r'^======== output type is (\w+) ========$',text,re.M)==['f32','i32','i16']
    rmses=re.findall(r'^RMSE: (\S+)$',text,re.M);assert len(rmses)==3 and all(float(v)==0 for v in rmses)
    timings=re.findall(r'^Average execution time: (\S+) \(us\)$',text,re.M);assert len(timings)==3
    result=json.loads((logs/'source-math.log').read_text())
    assert result['validation']=='PASS' and result['n']==10000000 and result['repetitions_per_family']==100 and result['source_output_fields']==60000000
    assert result['source_bit_exact'] and result['rng_raw_draws']==20000000
    assert (state/'state.bin').stat().st_size==280000024
    result.update(original_native_exit=0,frozen_hashes_unchanged=True,native_source_rmse=[float(v) for v in rmses],
                  snapshot_sha256=digest(state/'state.bin'),truth_status='source approximation error quantified; not a correctly-rounded or universal 1e-3 truth accuracy claim')
    save('standard-validation.json',result);code('standard-validation',0);status='standard-pass-ready-for-root-review'
    manifest['average_family_execution_us']={family:float(v) for family,v in zip(['f32','i32','i16'],timings)}
except Exception as error:
    save('standard-validation.json',dict(validation='FAIL',error=str(error)));code('standard-validation',1);status='failed-standard-validation'
manifest.update(final_status=status,finished=now(),wall_time_s=time.time()-started,source_math_runtime_s=math_time,
    standard_exit=native_exit,source_math_exit=math_exit,freeze_after_exit=int(bool(changed)),
    standard_validation_exit=int((logs/'standard-validation.exit').read_text()),
    native_pid=int((logs/'native.pid').read_text()) if (logs/'native.pid').exists() else None,
    validation='standard-validation.json',checkpoint='context_checkpoint_complete.md',frozen_hashes='freeze-before.sha256')
save('manifest.json',manifest)
save('context_checkpoint_inflight.md','# ATAN2 original standard completed\n\n'
    f'{status}; actualstandard.exit={native_exit}, source-math.exit={math_exit}, '
    f'standard-validation.exit={manifest["standard_validation_exit"]}, freeze-after.exit={int(bool(changed))}.\n'
    'No duplicate originalrun; see manifest/standard-validation/standard.log/time/source-math/frozen receipts.\n'
    'Rootreviewcommit after completecheckpoint; approximationtruth limits remain explicit.\n')
print(json.dumps(manifest,indent=2));sys.exit(0 if status=='standard-pass-ready-for-root-review' else 1)

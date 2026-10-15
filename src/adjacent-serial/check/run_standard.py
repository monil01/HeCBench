#!/usr/bin/env python3
"""One-shot foreground original standard; actual exits and full-state verifier.

No detach/nohup, retry, reduced work, extra native or automatic cleanup.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
src=Path(__file__).resolve().parents[1];root=src.parents[1]
logs=Path(sys.argv[1]).resolve();assert logs==root/'.porting-state/porting_logs/adjacent-serial'
events=json.loads((logs/'gates/events.json').read_text())
assert len(events)==70 and all(e['exit']==e['expected'] for e in events)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,value):(logs/name).write_text(value if isinstance(value,str) else json.dumps(value,indent=2)+'\n')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()
def code(name,value):save(name+'.exit',str(value)+'\n')
blocks=[64,128,256,512,1024]
rounded={b:(100000000+4*b-1)//(4*b)*(4*b) for b in blocks}
expected_bytes=3*sum(32+4*n for n in rounded.values())+32+4*rounded[1024]
assert shutil.disk_usage(root).free>expected_bytes+2*1024**3,'insufficient disk for actual evidence; no cleanup authorized'
with (logs/'standard.started').open('x') as f:f.write(now()+'\n')
start=time.time();save('wrapper.pid',str(os.getpid())+'\n')
files=[p for p in src.rglob('*') if p.is_file() and (p.suffix in ['.cpp','.h','.py','.o'] or p.name in ['main','accuracy','Makefile','CMakeLists.txt','README.md','.gitignore'])]
files += [p for model in ['omp','cuda'] for p in (root/f'src/adjacent-{model}').iterdir() if p.is_file() and p.suffix!='.o' and p.name!='main']
files += [logs/'upstream-block_adjacent_difference-1.17.2.cuh']
frozen={str(p.relative_to(root)):sha(p) for p in sorted(files)}
save('freeze-before.json',frozen);save('freeze-before.sha256',''.join(f'{h}  {p}\n' for p,h in frozen.items()))
manifest=dict(bench='adjacent',target='serial',driver='codex',source_reference='OMP host references; CUDA/CUB authoritative alias publication',
    final_status='source-frozen-standard-in-progress',started=now(),wrapper_pid=os.getpid(),prerequisite_gates=70,
    command='make -C src/adjacent-serial run (./main 100000000 1000)',error_tags=['B1','P1'],
    rounded_lengths=rounded,physical_kernel_calls=20000,coordinate_visits=4*1000*sum(rounded.values()),
    expected_evidence_bytes=expected_bytes,disk_free_before=shutil.disk_usage(root).free,
    qualifications='OMP in-place race not emulated; clean CUDA/CUB 4-item/lane publication semantics. Exact source host+independent integer operators, no measured GPU run. Reference arrays deduped by full native memcmp; actual inputs losslessly encoded by full scans and one canonical raw input.')
save('manifest.json',manifest)
save('context_checkpoint_inflight.md','# ADJACENT frozen original standard active\n\n'
    f'WrapperPID{os.getpid()}; foregroundmanaged make -C src/adjacent-serial run ->\n'
    './main100000000 1000,20,000kernelcalls/all5sizes/4itemsperlane.70prereqsPASS.\n'
    'Source/control/binaries/references frozen freeze-before.sha256.\n'
    'No duplicate/reduce/cancel. Actualstandard.exit then source-math.exit,\n'
    'standard-validation.exit and freeze-after.exit0 required beforepass.\n'
    'Runner remains foreground and will run fullactualsource/algebra validation\n'
    'automatically after native. Logs standard.log/time/source-math.log,\n'
    'state standard-state/, progress standard.status.json. Rootmaymonitor/reassign\n'
    'only this frozenlongjob; rootreviewscommits, allothers untouched.\n')
state=logs/'standard-state';state.mkdir()
args=['/usr/bin/time','-v','-o',str(logs/'standard.time'),'make','-C',str(src),'run']
save('standard.command.json',args);save('standard.start-epoch',str(time.time())+'\n')
with (logs/'standard.log').open('wb') as output:
    job=subprocess.Popen(args,cwd=root,env=dict(os.environ,ADJACENT_STATE_DIR=str(state)),stdout=output,stderr=subprocess.STDOUT)
    save('time-wrapper.pid',str(job.pid)+'\n');seen=set();last_status=0
    with (logs/'process-tree.log').open('w') as tree:
        while job.poll() is None:
            listing=subprocess.run(['ps','-eo','pid,ppid,args'],capture_output=True,text=True,check=True).stdout
            rows=[r.split(None,2) for r in listing.splitlines()[1:]];family={os.getpid()}
            for _ in range(5):family.update(int(r[0]) for r in rows if int(r[1]) in family)
            for row in rows:
                if int(row[0]) in family and row[0] not in seen and not row[2].startswith('ps '):
                    tree.write(' '.join(row)+'\n');tree.flush();seen.add(row[0])
                    if row[2]=='./main 100000000 1000':save('native.pid',row[0]+'\n')
            if time.time()-last_status>=30:
                save('standard.status.json',dict(stage='native-active-not-pass',updated=now(),elapsed_s=time.time()-start,
                    native_pid=int((logs/'native.pid').read_text()) if (logs/'native.pid').exists() else None,
                    evidence_files={p.name:p.stat().st_size for p in sorted(state.iterdir()) if p.is_file()},disk_free=shutil.disk_usage(root).free))
                last_status=time.time()
            time.sleep(1)
    native_exit=job.wait()
code('standard',native_exit);save('standard.finished',now()+'\n');save('standard.end-epoch',str(time.time())+'\n')
math_start=time.time();save('source-math.started',now()+'\n');save('standard.status.json',dict(stage='source-math-active-not-pass',updated=now(),standard_exit=native_exit))
with (logs/'source-math.log').open('wb') as output:
    math_job=subprocess.Popen([str(src/'accuracy'),str(state),'100000000','1000'],cwd=root,stdout=output,stderr=subprocess.STDOUT)
    save('source-math.pid',str(math_job.pid)+'\n');math_exit=math_job.wait()
math_time=time.time()-math_start;code('source-math',math_exit);save('source-math.finished',now()+'\n');save('source-math.runtime',str(math_time)+'\n')
changed=[p for p,h in frozen.items() if not (root/p).is_file() or sha(root/p)!=h]
save('freeze-after.json',dict(unchanged=not changed,changed=changed));code('freeze-after',int(bool(changed)))
try:
    assert native_exit==0 and math_exit==0,(native_exit,math_exit)
    assert not changed,changed
    text=(logs/'standard.log').read_text();assert re.findall(r'^(PASS|FAIL)$',text,re.M)==['PASS']*10
    timing=re.findall(r'^Average execution time of the kernels \(thread block size =\s*(\d+)\): (\S+) \(us\)$',text,re.M)
    assert [int(b) for b,_ in timing]==blocks
    result=json.loads((logs/'source-math.log').read_text())
    assert result['validation']=='PASS' and result['actual_output_values']==3*sum(rounded.values())
    assert result['source_bit_exact'] and result['independent_algebra_exact'] and result['timed_alias_final_included']
    for b,n in rounded.items():
        for phase in [1,2,3]:assert (state/f'b{b}-p{phase}.bin').stat().st_size==32+4*n
    assert (state/'b1024-p0.bin').stat().st_size==32+4*rounded[1024]
    result.update(original_native_exit=0,frozen_hashes_unchanged=True,native_source_PASS_count=10,
        actual_input_values_scanned=sum(rounded.values()),native_reference_values_deduped_by_full_memcmp=2*sum(rounded.values()),
        snapshot_sha256={p.name:sha(p) for p in sorted(state.iterdir()) if p.is_file()})
    save('standard-validation.json',result);code('standard-validation',0);status='standard-pass-ready-for-root-review'
    manifest['average_pair_execution_us']={b:float(v) for b,v in timing}
except Exception as error:
    save('standard-validation.json',dict(validation='FAIL',error=str(error)));code('standard-validation',1);status='failed-standard-validation'
manifest.update(final_status=status,finished=now(),wall_time_s=time.time()-start,source_math_runtime_s=math_time,
    standard_exit=native_exit,source_math_exit=math_exit,freeze_after_exit=int(bool(changed)),
    standard_validation_exit=int((logs/'standard-validation.exit').read_text()),
    native_pid=int((logs/'native.pid').read_text()) if (logs/'native.pid').exists() else None,
    validation='standard-validation.json',checkpoint='context_checkpoint_complete.md',frozen_hashes='freeze-before.sha256')
save('manifest.json',manifest);save('standard.status.json',dict(stage=status,updated=now(),standard_exit=native_exit,source_math_exit=math_exit,validation_exit=manifest['standard_validation_exit']))
save('context_checkpoint_inflight.md','# ADJACENT original native and post-validation completed\n\n'
    f'{status}; actualstandard.exit={native_exit}, source-math.exit={math_exit}, '
    f'standard-validation.exit={manifest["standard_validation_exit"]}, freeze-after.exit={int(bool(changed))}.\n'
    'See manifest/standard-validation/standard.log/time/source-math/frozen receipts.\n'
    'No duplicate originalrun; rootreviewcommit only after all0.\n')
save('context_checkpoint_complete.md','# ADJACENT automatic completion receipt\n\n'
    f'Actual status {status}. See manifest.json and standard-validation.json for realexits,\n'
    'allactualarrays/timedalias/source+independent exactness/hashes/runtime.\n'
    'Read context_checkpoint_frozen_handoff.md for exact source reviewset and\n'
    'handoffpolicy; rootreviewcommit only after standard/source-math/validation/hash all0.\n')
print(json.dumps(manifest,indent=2));sys.exit(0 if status=='standard-pass-ready-for-root-review' else 1)

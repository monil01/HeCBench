#!/usr/bin/env python3
"""One-shot managed-foreground original standard and actual full-state gates.

No detach/nohup, automatic retry, native duplicate, reduced mode or cleanup.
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
logs=Path(sys.argv[1]).resolve();assert logs==root/'.porting-state/porting_logs/bsearch-serial'
events=json.loads((logs/'gates/events.json').read_text())
assert len(events)==66 and all(e['exit']==e['expected'] for e in events)
literal=json.loads((logs/'source-literal-identity.json').read_text())
assert all(literal['bs'+str(k)]['literal_operations_branches_equal'] for k in range(1,5))
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(name,value):(logs/name).write_text(value if isinstance(value,str) else json.dumps(value,indent=2)+'\n')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while data:=f.read(1024*1024):h.update(data)
    return h.hexdigest()
def code(name,value):save(name+'.exit',str(value)+'\n')
def owned_process_tree(pid):
    result=[];pending=[pid];seen=set()
    while pending:
        item=pending.pop()
        if item in seen:continue
        seen.add(item)
        try:
            process=Path('/proc')/str(item)
            args=(process/'cmdline').read_bytes().rstrip(b'\0').replace(b'\0',b' ').decode(errors='replace')
            if args:result.append((item,args))
            pending.extend(int(child) for child in (process/'task'/str(item)/'children').read_text().split())
        except (FileNotFoundError,ProcessLookupError):pass
    return result
size=8388608;count=2*size
expected_bytes=6*64+3*size*4+5*count*8
assert expected_bytes<4*1024**3 and shutil.disk_usage(root).free>expected_bytes+2*1024**3,'insufficient disk; no cleanup authorized'
with (logs/'standard.started').open('x') as f:f.write(now()+'\n')
started=time.time();save('wrapper.pid',str(os.getpid())+'\n')
files=[p for p in src.rglob('*') if p.is_file() and (p.suffix in ['.cpp','.h','.py','.o'] or p.name in ['main','accuracy','Makefile','CMakeLists.txt','README.md','.gitignore'])]
files += [p for model in ['omp','cuda'] for p in (root/f'src/bsearch-{model}').iterdir() if p.is_file() and p.suffix!='.o' and p.name!='main']
files += [logs/'audit_literal.py',logs/'source-literal-identity.json']
frozen={str(p.relative_to(root)):sha(p) for p in sorted(files)}
save('freeze-before.json',frozen);save('freeze-before.sha256',''.join(f'{h}  {p}\n' for p,h in frozen.items()))
manifest=dict(bench='bsearch',target='serial',driver='codex',source_reference='OMP/CUDA original four search methods and DEBUG interval reference',
    final_status='source-frozen-standard-in-progress',started=now(),wrapper_pid=os.getpid(),prerequisite_gates=66,
    command='make -C src/bsearch-serial run (./main 8388608 100)',error_tags=['B1','S1','P1'],
    a_size=size,query_count=count,repetitions_each_method=100,physical_search_passes=400,query_searches=4*100*count,
    expected_evidence_bytes=expected_bytes,disk_free_before=shutil.disk_usage(root).free,
    qualifications='Original rightmost-interval and method-specific sentinel/NaN behavior, not generic lower_bound. bs4 per-team publication restored; safe inactive-lane tail policy has no native domain change. No measured GPU run or precision upgrade.')
save('manifest.json',manifest)
save('context_checkpoint_inflight.md','# BSEARCH source-frozen sole original standard active\n\n'
    f'WrapperPID{os.getpid()}; foregroundmanaged make -C src/bsearch-serial run ->\n'
    './main8388608 100, allfourmethods/400passes.66prerequisites PASS.\n'
    'Source/control/defaultbinaries/references freeze-before.sha256.\n'
    'No duplicate/reduce/cancel. Actualstandard.exit then source-math.exit,\n'
    'standard-validation.exit and freeze-after.exit0 required beforepass.\n'
    'Runner automatically executes fullactualsource/independentrank/RNG/clear\n'
    'validation after native. Logs standard.log/time/source-math.log, state\n'
    'standard-state/, live standard.status.json. Rootmaymonitor/reassign only\n'
    'this frozenlongjob; reviewcommit after actualall0. Allotherports untouched.\n')
state=logs/'standard-state';state.mkdir()
args=['/usr/bin/time','-v','-o',str(logs/'standard.time'),'make','-C',str(src),'run']
save('standard.command.json',args);save('standard.start-epoch',str(time.time())+'\n')
with (logs/'standard.log').open('wb') as output:
    job=subprocess.Popen(args,cwd=root,env=dict(os.environ,BSEARCH_STATE_DIR=str(state)),stdout=output,stderr=subprocess.STDOUT)
    save('time-wrapper.pid',str(job.pid)+'\n');seen=set();last_status=0
    with (logs/'process-tree.log').open('w') as tree:
        while job.poll() is None:
            for pid,command in owned_process_tree(os.getpid()):
                if pid not in seen:tree.write(f'{pid} {command}\n');tree.flush();seen.add(pid)
                if command=='./main 8388608 100':save('native.pid',str(pid)+'\n')
            if time.time()-last_status>=30:
                save('standard.status.json',dict(stage='native-active-not-pass',updated=now(),elapsed_s=time.time()-started,
                    native_pid=int((logs/'native.pid').read_text()) if (logs/'native.pid').exists() else None,
                    evidence_files={p.name:p.stat().st_size for p in sorted(state.iterdir()) if p.is_file()},disk_free=shutil.disk_usage(root).free))
                last_status=time.time()
            time.sleep(1)
    native_exit=job.wait()
code('standard',native_exit);save('standard.finished',now()+'\n');save('standard.end-epoch',str(time.time())+'\n')
math_start=time.time();save('source-math.started',now()+'\n');save('standard.status.json',dict(stage='source-math-active-not-pass',updated=now(),standard_exit=native_exit))
with (logs/'source-math.log').open('wb') as output:
    math_job=subprocess.Popen([str(src/'accuracy'),str(state),'8388608','100','4'],cwd=root,stdout=output,stderr=subprocess.STDOUT)
    save('source-math.pid',str(math_job.pid)+'\n');math_exit=math_job.wait()
math_time=time.time()-math_start;code('source-math',math_exit);save('source-math.finished',now()+'\n');save('source-math.runtime',str(math_time)+'\n')
changed=[p for p,h in frozen.items() if not (root/p).is_file() or sha(root/p)!=h]
save('freeze-after.json',dict(unchanged=not changed,changed=changed));code('freeze-after',int(bool(changed)))
try:
    assert native_exit==0 and math_exit==0,(native_exit,math_exit)
    assert not changed,changed
    text=(logs/'standard.log').read_text();assert 'incorrect result' not in text
    timing=re.findall(r'^Average device execution time \(bs([1-4])\) (\S+) \(s\)$',text,re.M)
    assert [int(m) for m,_ in timing]==[1,2,3,4]
    result=json.loads((logs/'source-math.log').read_text())
    assert result['validation']=='PASS' and result['all_four_actual_result_values']==4*count and result['final_debug_clear_values']==count
    assert result['source_exact'] and result['independent_rank_and_invariants_exact'] and result['rng_raw_draws']==count
    assert (state/'state-0.bin').stat().st_size==64+3*size*4
    for method in range(1,6):assert (state/f'state-{method}.bin').stat().st_size==64+count*8
    result.update(original_native_exit=0,frozen_hashes_unchanged=True,
        snapshot_sha256={p.name:sha(p) for p in sorted(state.iterdir()) if p.is_file()})
    save('standard-validation.json',result);code('standard-validation',0);status='standard-pass-ready-for-root-review'
    manifest['average_execution_seconds']={method:float(value) for method,value in timing}
except Exception as error:
    save('standard-validation.json',dict(validation='FAIL',error=str(error)));code('standard-validation',1);status='failed-standard-validation'
manifest.update(final_status=status,finished=now(),wall_time_s=time.time()-started,source_math_runtime_s=math_time,
    standard_exit=native_exit,source_math_exit=math_exit,freeze_after_exit=int(bool(changed)),
    standard_validation_exit=int((logs/'standard-validation.exit').read_text()),
    native_pid=int((logs/'native.pid').read_text()) if (logs/'native.pid').exists() else None,
    validation='standard-validation.json',checkpoint='context_checkpoint_complete.md',frozen_hashes='freeze-before.sha256')
save('manifest.json',manifest);save('standard.status.json',dict(stage=status,updated=now(),standard_exit=native_exit,source_math_exit=math_exit,validation_exit=manifest['standard_validation_exit']))
save('context_checkpoint_inflight.md','# BSEARCH original native and actual full-state gates completed\n\n'
    f'{status}; actualstandard.exit={native_exit}, source-math.exit={math_exit}, '
    f'standard-validation.exit={manifest["standard_validation_exit"]}, freeze-after.exit={int(bool(changed))}.\n'
    'See manifest/standard-validation/standard.log/time/source-math/frozen receipts.\n'
    'No duplicate originalrun; rootreviewcommit only after all0.\n')
save('context_checkpoint_complete.md','# BSEARCH automatic completion receipt\n\n'
    f'Actual status {status}. See manifest.json and standard-validation.json for realexits,\n'
    'full actual source/rank/invariants/RNG/clear/hashes/runtime. Read\n'
    'context_checkpoint_frozen_handoff.md for exact source set/session/policy.\n'
    'Rootreviewcommit only after standard/source-math/validation/hash all0.\n')
print(json.dumps(manifest,indent=2));sys.exit(0 if status=='standard-pass-ready-for-root-review' else 1)

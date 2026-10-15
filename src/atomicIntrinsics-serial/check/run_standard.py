#!/usr/bin/env python3
"""One managed foreground original run; durable actual exits, never detached."""
import hashlib,json,os,pathlib,subprocess,sys,time
SRC=pathlib.Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
PRIVATE=ROOT/'.porting-state/porting_logs/atomicIntrinsics-serial'
LOG=PRIVATE/'recovery'
def write(name,value):
    (LOG/name).write_text(str(value)+'\n')
def dump(name,value): write(name,json.dumps(value,indent=2))
def event(msg):
    line=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+msg
    with (LOG/'runner-events.log').open('a') as f: f.write(line+'\n')
    print(line,flush=True)
def owned_sources():
    return sorted(p for p in SRC.rglob('*') if p.is_file() and
      (p.suffix in ['.cpp','.h','.py','.md'] or p.name in ['Makefile','CMakeLists.txt','.gitignore']) and
      '__pycache__' not in p.parts and 'build' not in p.parts)
def snapshot():
    paths=owned_sources()+[SRC/'main',SRC/'main.o',SRC/'kernels.o',LOG/'accuracy']
    audit=json.loads((LOG/'source-audit.json').read_text())
    paths += [ROOT/p for p in audit['upstream_sha256']]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
def freeze_check():
    expected=json.loads((LOG/'freeze-before.json').read_text())
    current=snapshot()
    dump('freeze-after.json',current)
    ok=expected==current
    write('freeze-after.exit',0 if ok else 1)
    return ok
def manifest(status,**kw):
    value=dict(bench='atomicIntrinsics',target='serial',driver='codex',source_reference='cuda',
      final_status=status,source_files=[str(p.relative_to(ROOT)) for p in owned_sources()],
      original_command='make -C src/atomicIntrinsics-serial run # ./main 27 100',
      shapes=dict(exponent=27,len=134217728,repeat=100,types=['int32','uint32'],calls_per_type=200,logical_lane_visits=53687091200),
      rng_draws=0,capture_bytes=144,source_policy='P1: explicit 32-bit wrapping arithmetic and PTX shl32 zero for count>=32; no undefined-C++ parity assertion',
      gates=str((LOG/'gates.json').relative_to(ROOT)),
      standard_log=str((LOG/'standard.log').relative_to(ROOT)),
      standard_exit=str((LOG/'standard.exit').relative_to(ROOT)),
      source_math_log=str((LOG/'source-math.log').relative_to(ROOT)),
      source_math_exit=str((LOG/'source-math.exit').relative_to(ROOT)),
      validation_exit=str((LOG/'standard-validation.exit').relative_to(ROOT)),
      failures=str((LOG/'errors.md').relative_to(ROOT)),**kw)
    (PRIVATE/'manifest.json').write_text(json.dumps(value,indent=2)+'\n')
def tracked_job():
    processes=[]
    def walk(pid,depth):
        try:
            path=pathlib.Path('/proc')/str(pid)
            cmd=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode().strip()
            processes.append(dict(pid=pid,depth=depth,command=cmd))
            for child in (path/'task'/str(pid)/'children').read_text().split(): walk(int(child),depth+1)
        except (FileNotFoundError,ProcessLookupError): pass
    walk(os.getpid(),0)
    dump('standard-processes.json',processes)
    for p in processes:
        if p['command']=='./main 27 100': write('native.pid',p['pid'])
def validate():
    assert (LOG/'standard.exit').read_text().strip()=='0','native not exit0'
    assert (LOG/'source-math.exit').read_text().strip()=='0','source/math not exit0'
    text=(LOG/'standard.log').read_text()
    assert text.count('PASS\n')==2 and 'FAIL' not in text
    assert text.count('Average kernel execution time: ')==2
    assert (LOG/'actual.bin').stat().st_size==144
    assert (LOG/'gates.exit').read_text().strip()=='0'
    assert freeze_check(),'source/binary changed'
    values=json.loads((LOG/'gates.json').read_text())
    assert len(values)==69 and all(x['exit']==x['expected_exit'] for x in values)
    receipt=dict(status='PASS',command='make run -> ./main 27 100',standard_exit=0,
      source_math_exit=0,freeze_exit=0,all_source_fields=36,
      independent='wide128 count/ring, signed/unsigned extrema, bit interval AND, finite-support OR, xor groups, cycles18/138',
      capture_sha256=hashlib.sha256((LOG/'actual.bin').read_bytes()).hexdigest(),
      runtime_s=float((LOG/'standard.runtime').read_text()),gates=len(values),
      source_policy='P1: CUDA fixed-width ring + explicit PTX shift; not undefined-C++ parity')
    dump('standard-validation.json',receipt);write('standard-validation.exit',0)
    manifest('standard-pass-with-documented-P1',validation=receipt)
    event('all actual native/source/math/frozen gates PASS under documented 32-bit policy')
def main():
    LOG.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['--verify']:
        # No native launch or replay; retained real source/math receipts + all hashes.
        if not all((LOG/name).exists() and (LOG/name).read_text().strip()=='0'
                   for name in ['standard.exit','source-math.exit']):
            raise SystemExit('Not complete: refusing verify without altering inflight receipts')
        validate();return
    if sys.argv[1:]: raise ValueError('usage: run_standard.py [--verify]')
    try:
        with (LOG/'standard.started').open('x') as f:
            f.write(json.dumps(dict(runner_pid=os.getpid(),start_epoch=time.time()))+'\n')
    except FileExistsError:
        raise SystemExit('Refusing duplicate original run: standard.started exists')
    assert (LOG/'gates.exit').read_text().strip()=='0'
    frozen=snapshot();dump('freeze-before.json',frozen)
    write('freeze-before.sha256','\n'.join(h+'  '+p for p,h in frozen.items()))
    manifest('standard-in-progress',runner_pid=os.getpid(),pending=['actual original exit0','all actual source CPU and independent ring math','final frozen validation'])
    event('launch original make run; sole managed foreground run')
    start=time.time();write('standard.start-epoch',start)
    env={**os.environ,'ATOMIC_CAPTURE':str(LOG/'actual.bin')}
    with (LOG/'standard.log').open('wb') as f:
        job=subprocess.Popen(['/usr/bin/time','-v','-o',str(LOG/'standard.time'),'make','run'],cwd=SRC,stdout=f,stderr=subprocess.STDOUT,env=env)
        write('standard.pid',job.pid)
        for _ in range(20):
            tracked_job()
            if (LOG/'native.pid').exists() or job.poll() is not None: break
            time.sleep(0.1)
        result=job.wait()
    write('standard.exit',result);write('standard.end-epoch',time.time());write('standard.runtime',time.time()-start)
    event(f'original actual exit{result}; runtime {time.time()-start:.3f}s')
    assert result==0,'original native failed'
    assert freeze_check(),'frozen hashes changed before source/math'
    start=time.time();write('source-math.start-epoch',start)
    with (LOG/'source-math.log').open('wb') as f:
        cmd=[str(LOG/'accuracy'),str(LOG/'actual.bin'),'27','100']
        dump('source-math.command.json',cmd)
        job=subprocess.Popen(cmd,cwd=SRC,stdout=f,stderr=subprocess.STDOUT)
        write('source-math.pid',job.pid)
        result=job.wait()
    write('source-math.exit',result);write('source-math.end-epoch',time.time());write('source-math.runtime',time.time()-start)
    event(f'full actual source CPU and independent algebra exit{result}; runtime {time.time()-start:.3f}s')
    validate()
if __name__=='__main__':
    try: main()
    except Exception as e:
        event(f'FAIL {type(e).__name__}: {e}')
        write('standard-validation.exit',1)
        manifest('validation-failed',failure=str(e))
        raise

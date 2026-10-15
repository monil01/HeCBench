#!/usr/bin/env python3
"""One-shot full1 diagnostics or original100 perprecision, foreground only."""
import hashlib,json,os,pathlib,subprocess,sys,time
SRC=pathlib.Path(__file__).resolve().parents[1];ROOT=SRC.parents[1]
PRIVATE=ROOT/'.porting-state/porting_logs/hellinger-serial';BASE=PRIVATE/'recovery'
DIAG='--diagnostic' in sys.argv[1:];VERIFY='--verify' in sys.argv[1:]
LOG=BASE/('diagnostic' if DIAG else 'standard');REPEAT=1 if DIAG else 100
def sha(p):
    digest=hashlib.sha256()
    with p.open('rb') as f:
        while chunk:=f.read(1024*1024):digest.update(chunk)
    return digest.hexdigest()
def write(name,x):(LOG/name).write_text(str(x)+'\n')
def dump(name,x):write(name,json.dumps(x,indent=2))
def event(x):
    line=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+x
    with (LOG/'events.log').open('a') as f:f.write(line+'\n')
    print(line,flush=True)
def sources():
    return sorted(p for p in SRC.rglob('*') if p.is_file() and
      (p.suffix in ['.cpp','.h','.py','.md'] or p.name in ['Makefile','CMakeLists.txt','.gitignore','LICENSE']) and
      not any(x in p.parts for x in ['build','__pycache__']))
def snapshot():
    upstream=json.loads((BASE/'source-audit.json').read_text())['upstream_sha256']
    paths=sources()+list(SRC.glob('*.fp32.*.o'))+list(SRC.glob('*.fp64.*.o'))
    paths += [SRC/p for p in ['main','main-fp64','main-noverify','main-fp64-noverify']]
    paths += [BASE/'accuracy-fp32',BASE/'accuracy-fp64']+[ROOT/p for p in upstream]
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(set(paths))}
def captures():return {str(p.relative_to(ROOT)):sha(p) for p in sorted(LOG.glob('fp*/*.bin'))}
def frozen():
    original=json.loads((LOG/'freeze-before.json').read_text());now=snapshot()
    dump('freeze-after.json',now);write('freeze-after.exit',0 if original==now else 1)
    assert original==now,'frozen source/binary/oracle/upstream changed'
def manifest(status,**extra):
    d=dict(bench='hellinger',target='serial',driver='codex',source_reference='OMP fullrows + owned original VerifyResult',
      final_status=status,mode='full1-diagnostic' if DIAG else 'original100-bothprecisions',
      shapes=dict(M=768,N=1536,P=3072,repeat=REPEAT,precision=['fp32','fp64'],VERIFY=True),
      terms_per_precision=3623878656*REPEAT,source_files=[str(p.relative_to(ROOT)) for p in sources()],
      policy='No numerical precision/tolerance/work change; CUDA FP64 sizeof(int) resultcopy is nonauthoritative; no GPU/offload parity claimed',
      artifacts_budget_bytes=500000000,forecast_diagnostics_and_standards_bytes=254803968,
      gates=str((BASE/'gates.json').relative_to(ROOT)),proof_directory=str(LOG.relative_to(ROOT)),**extra)
    (PRIVATE/'manifest.json').write_text(json.dumps(d,indent=2)+'\n')
def track(prefix):
    rows=[]
    def visit(pid,depth):
        try:
            path=pathlib.Path('/proc')/str(pid);cmd=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode().strip()
            rows.append(dict(pid=pid,depth=depth,command=cmd))
            if cmd in [f'./main {REPEAT}',f'./main-fp64 {REPEAT}',f'{SRC}/main {REPEAT}',f'{SRC}/main-fp64 {REPEAT}']:write(prefix+'.native.pid',pid)
            for p in (path/'task'/str(pid)/'children').read_text().split():visit(int(p),depth+1)
        except (FileNotFoundError,ProcessLookupError):pass
    visit(os.getpid(),0);dump(prefix+'.processes.json',rows)
def validate():
    for precision in ['fp32','fp64']:
        for stage in ['native','math']:assert (LOG/(precision+'.'+stage+'.exit')).read_text().strip()=='0',precision+stage
        text=(LOG/(precision+'.native.log')).read_text();assert text.count('PASS\n')==1 and 'FAIL' not in text
        assert 'Problem size: c(768,3072) = a(768,1536) * b(1536,3072)' in text
        math=(LOG/(precision+'.math.log')).read_text();assert 'PASS full actual sourceCPU + independent LD stored/ideal probabilities' in math
    assert (BASE/'gates.exit').read_text().strip()=='0'
    gates=json.loads((BASE/'gates.json').read_text());assert len(gates)==82 and all(g['exit']==g['expected'] for g in gates)
    expected=json.loads((LOG/'capture-before-math.json').read_text());assert captures()==expected and len(expected)==8,'capture checksum changed'
    assert sum(p.stat().st_size for p in LOG.glob('fp*/*.bin'))==127401984
    frozen()
    proof=dict(status='PASS',mode='full1diagnostic' if DIAG else 'full100standard',native_exits={'fp32':0,'fp64':0},math_exits={'fp32':0,'fp64':0},freeze_exit=0,gates=82,
      capture_sha256=expected,capture_bytes=127401984,
      math_reports={p:(LOG/(p+'.math.log')).read_text().splitlines()[-2] for p in ['fp32','fp64']},
      runtimes={p:{s:float((LOG/(p+'.'+s+'.runtime')).read_text()) for s in ['native','math']} for p in ['fp32','fp64']})
    dump('validation.json',proof);write('validation.exit',0)
    manifest('full-shape-one-diagnostics-pass' if DIAG else 'original100-fp32-fp64-standard-pass',validation=proof)
    event('all actual source/math/capture/frozen gates closed for both precisions')
def main():
    assert all(x in ['--diagnostic','--verify'] for x in sys.argv[1:])
    LOG.mkdir(parents=True,exist_ok=True)
    if VERIFY:
        if not all((LOG/(p+'.math.exit')).exists() and (LOG/(p+'.math.exit')).read_text().strip()=='0' for p in ['fp32','fp64']):raise SystemExit('Not complete; preserve inflight state')
        validate();return
    try:
        with (LOG/'started').open('x') as f:f.write(json.dumps(dict(runner_pid=os.getpid(),repeat=REPEAT,start_epoch=time.time()))+'\n')
    except FileExistsError:raise SystemExit('Refusing duplicate full diagnostic/standard')
    assert (BASE/'gates.exit').read_text().strip()=='0'
    if not DIAG:assert (BASE/'diagnostic/validation.exit').read_text().strip()=='0','diagnostics not actually closed'
    existing=sum(p.stat().st_size for p in PRIVATE.rglob('*') if p.is_file())
    future=254803968 if DIAG else 127401984
    free=os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize
    dump('disk-preflight.json',dict(existing_owned_bytes=existing,forecast_remaining_full_captures=future,conservative_total=existing+future,budget=500000000,filesystem_free=free))
    assert existing+future+10000000<500000000 and free>future+100000000,'artifact budget/preflight cannot fit'
    initial=snapshot();dump('freeze-before.json',initial);write('freeze-before.sha256','\n'.join(h+'  '+p for p,h in initial.items()))
    manifest('full-shape-one-diagnostic-in-progress' if DIAG else 'original100-frozen-in-progress',runner_pid=os.getpid(),pending=['real native exits for bothprecisions','all actual source and independent LD math','frozen checksums'])
    hashes={}
    for precision,fp64 in [('fp32','no'),('fp64','yes')]:
        cap=LOG/precision;cap.mkdir(exist_ok=False)
        if DIAG:cmd=[str(SRC/('main-fp64' if fp64=='yes' else 'main')),'1']
        else:cmd=['make','run','FP64='+fp64,'VERIFY=yes']
        native=['/usr/bin/time','-v','-o',str(LOG/(precision+'.native.time')),*cmd]
        dump(precision+'.native.command.json',native);begin=time.time();write(precision+'.native.start-epoch',begin)
        event(f'launch sole {precision} repeat{REPEAT} fullrows')
        with (LOG/(precision+'.native.log')).open('wb') as f:
            job=subprocess.Popen(native,cwd=SRC,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'HELLINGER_CAPTURE_DIR':str(cap)})
            write(precision+'.time.pid',job.pid)
            for _ in range(20):
                track(precision)
                if (LOG/(precision+'.native.pid')).exists() or job.poll() is not None:break
                time.sleep(.1)
            result=job.wait()
        write(precision+'.native.exit',result);write(precision+'.native.runtime',time.time()-begin);write(precision+'.native.end-epoch',time.time())
        event(f'{precision} actual native exit{result}, elapsed{time.time()-begin:.3f}s');assert result==0,precision+' native failure'
        frozen();hashes.update({str(p.relative_to(ROOT)):sha(p) for p in cap.glob('*.bin')});dump('capture-before-math.json',hashes)
        cmd=[str(BASE/('accuracy-'+precision)),str(cap),'768','1536','3072'];dump(precision+'.math.command.json',cmd);begin=time.time()
        with (LOG/(precision+'.math.log')).open('wb') as f:
            job=subprocess.Popen(cmd,cwd=SRC,stdout=f,stderr=subprocess.STDOUT);write(precision+'.math.pid',job.pid);result=job.wait()
        write(precision+'.math.exit',result);write(precision+'.math.runtime',time.time()-begin)
        event(f'{precision} full-field actual math exit{result}');assert result==0,precision+' independent math failure'
    validate()
if __name__=='__main__':
    try:main()
    except Exception as e:
        event(f'FAIL {type(e).__name__}: {e}');write('validation.exit',1);manifest('validation-failed',failure=str(e));raise

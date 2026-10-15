#!/usr/bin/env python3
"""One foreground original two-case make run; no detach/duplicate native."""
import hashlib,json,os,pathlib,subprocess,sys,time
SRC=pathlib.Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
PRIVATE=ROOT/'.porting-state/porting_logs/atomicCost-serial'
LOG=PRIVATE/'recovery'
CAPTURE=LOG/'full'
def write(name,x): (LOG/name).write_text(str(x)+'\n')
def dump(name,x): write(name,json.dumps(x,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def event(msg):
    line=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+msg
    with (LOG/'runner-events.log').open('a') as f:f.write(line+'\n')
    print(line,flush=True)
def sources():
    return sorted(p for p in SRC.rglob('*') if p.is_file() and
        (p.suffix in ['.cpp','.h','.py','.md'] or p.name in ['Makefile','CMakeLists.txt','.gitignore']) and
        not any(x in p.parts for x in ['build','__pycache__']))
def snapshot():
    upstream=json.loads((LOG/'source-audit.json').read_text())['upstream_sha256']
    paths=sources()+[SRC/'main',SRC/'main.o',SRC/'kernels.o',LOG/'accuracy',LOG/'source_cpu.cpp']+[ROOT/p for p in upstream]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def captures():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(CAPTURE.glob('*.rle'))}
def frozen():
    before=json.loads((LOG/'freeze-before.json').read_text());after=snapshot()
    dump('freeze-after.json',after);ok=before==after;write('freeze-after.exit',0 if ok else 1)
    assert ok,'source/binary/oracle/upstream hashes changed'
def manifest(status,**extra):
    value=dict(bench='atomicCost',target='serial',driver='codex',source_reference='OMP arithmetic / CUDA zero initialization',
      final_status=status,source_files=[str(p.relative_to(ROOT)) for p in sources()],
      original_command='make -C src/atomicCost-serial run -> ./main 1 10 then ./main 16 10',
      length=922521600,shapes=[[1,10],[16,10]],families=['binary64','int32','binary32'],
      physical_kernel_calls=120,inner_additions=110702592000,actual_words=5881075200,
      RNG_draws=0,raw_output_bytes=31365734400,lossless_encoding='actual adjacent pair RLE, every byte scanned and every word validated',
      source_policy='P1 CUDA-defined zeros, original OMP map alloc not initialized; standard exact values<=80, custom FP32 plateau and int conversion disclosed',
      gates=str((LOG/'gates.json').relative_to(ROOT)),standard_log=str((LOG/'standard.log').relative_to(ROOT)),
      standard_exit=str((LOG/'standard.exit').relative_to(ROOT)),source_math_exit=str((LOG/'source-math.exit').relative_to(ROOT)),
      validation_exit=str((LOG/'standard-validation.exit').relative_to(ROOT)),errors=str((LOG/'errors.md').relative_to(ROOT)),**extra)
    (PRIVATE/'manifest.json').write_text(json.dumps(value,indent=2)+'\n')
def track(seen):
    tree=[]
    def visit(pid,depth):
        try:
            p=pathlib.Path('/proc')/str(pid)
            command=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode().strip()
            row=dict(pid=pid,depth=depth,command=command);tree.append(row)
            if command in ['./main 1 10','./main 16 10']:
                if str(pid) not in seen:
                    seen[str(pid)]=dict(**row,first_seen=time.time());event(f'native observed PID{pid} {command}')
                seen[str(pid)]['last_seen']=time.time()
            for child in (p/'task'/str(pid)/'children').read_text().split():visit(int(child),depth+1)
        except (FileNotFoundError,ProcessLookupError):pass
    visit(os.getpid(),0)
    dump('standard-processes.json',tree);dump('native-processes.json',seen)
def validate():
    for name in ['standard.exit','source-math.exit','gates.exit']:
        assert (LOG/name).read_text().strip()=='0',name+' not actual exit0'
    text=(LOG/'standard.log').read_text()
    assert text.count('PASS\n')==6 and 'FAIL' not in text
    assert text.count('Average execution time of WithAtomicOnGlobalMem:')==6
    assert text.count('Average execution time of WithoutAtomicOnGlobalMem:')==6
    assert text.count('./main 1 10')==1 and text.count('./main 16 10')==1
    prior=json.loads((LOG/'capture-before-math.json').read_text())
    assert captures()==prior and len(prior)==6,'full actual capture checksum changed'
    receipts=json.loads((LOG/'source-math.json').read_text())
    assert len(receipts)==6 and all(r['exit']==0 for r in receipts)
    for row in receipts:
        assert (LOG/row['log']).read_text().startswith('PASS full actual sourceCPU + independent exact math')
    gates=json.loads((LOG/'gates.json').read_text())
    assert len(gates)==68 and all(r['exit']==r['expected_exit'] for r in gates)
    frozen()
    result=dict(status='PASS',standard_exit=0,source_math_exit=0,freeze_exit=0,gates=68,
      native_exits={'1 10':'0 proven by sequential fail-fast make exit0','16 10':'0 proven by sequential fail-fast make exit0'},
      native_runtime_s=float((LOG/'standard.runtime').read_text()),source_math_runtime_s=float((LOG/'source-math.runtime').read_text()),
      exact_output_words=5881075200,full_source_CPU_variants=12,
      capture_sha256=prior,capture_bytes=sum(p.stat().st_size for p in CAPTURE.glob('*.rle')),
      independent='integer interval odd counts; exact bits; wide/projected ring; explicit sequential binary32 rounding limit',
      source_policy='P1 CUDA-defined zeros rather than unspecified OMP alloc device state; no standard numerical drift')
    dump('standard-validation.json',result);write('standard-validation.exit',0)
    manifest('standard-pass-with-documented-P1-initialization',validation=result)
    event('both original cases/all3families/fullsourceCPU/independentmath/freeze PASS')
def main():
    LOG.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['--verify']:
        if not all((LOG/p).exists() and (LOG/p).read_text().strip()=='0' for p in ['standard.exit','source-math.exit']):
            raise SystemExit('Not complete; no inflight receipt changes')
        validate();return
    if sys.argv[1:]:raise SystemExit('usage: run_standard.py [--verify]')
    try:
        with (LOG/'standard.started').open('x') as f:f.write(json.dumps(dict(runner_pid=os.getpid(),start_epoch=time.time()))+'\n')
    except FileExistsError:raise SystemExit('Refusing duplicate original native run')
    assert (LOG/'gates.exit').read_text().strip()=='0'
    CAPTURE.mkdir(exist_ok=False)
    initial=snapshot();dump('freeze-before.json',initial)
    write('freeze-before.sha256','\n'.join(h+'  '+p for p,h in initial.items()))
    manifest('standard-in-progress',runner_pid=os.getpid(),pending=['both actual original native exits','full source CPU and independent complete outputs','frozen checksum validation'])
    start=time.time();write('standard.start-epoch',start)
    event('launch sole original make run, both1/10 and16/10')
    with (LOG/'standard.log').open('wb') as f:
        cmd=['/usr/bin/time','-v','-o',str(LOG/'standard.time'),'make','run']
        dump('standard.command.json',cmd)
        job=subprocess.Popen(cmd,cwd=SRC,env={**os.environ,'ATOMIC_COST_CAPTURE_DIR':str(CAPTURE)},stdout=f,stderr=subprocess.STDOUT)
        write('standard.pid',job.pid);seen={}
        while job.poll() is None:track(seen);time.sleep(0.25)
        result=job.wait()
    write('standard.exit',result);write('standard.end-epoch',time.time());write('standard.runtime',time.time()-start)
    event(f'original both-case make actual exit{result}; runtime{time.time()-start:.3f}s')
    assert result==0,'native make failed'
    frozen();assert len(captures())==6,'incomplete actual capture set'
    dump('capture-before-math.json',captures())
    start=time.time();write('source-math.start-epoch',start);receipts=[]
    for size in [1,16]:
        for family in [1,2,3]:
            name=f'full-actual-{size}-{family}'
            cmd=[str(LOG/'accuracy'),str(CAPTURE/f'shape-{size}-family-{family}.rle'),'922521600',str(size),'10',str(family)]
            dump(name+'.command.json',cmd);begin=time.time();event(f'full sourceCPU+independent math {name}')
            with (LOG/(name+'.log')).open('wb') as f:
                job=subprocess.Popen(cmd,cwd=SRC,stdout=f,stderr=subprocess.STDOUT)
                write(name+'.pid',job.pid);write('source-math.pid',job.pid);result=job.wait()
            write(name+'.exit',result);write(name+'.runtime',time.time()-begin)
            receipts.append(dict(shape=[size,10],family=family,exit=result,runtime_s=time.time()-begin,command=cmd,log=name+'.log'))
            dump('source-math.json',receipts)
            if result!=0:
                write('source-math.exit',result);raise RuntimeError(name+' actual source/math failed')
    write('source-math.exit',0);write('source-math.end-epoch',time.time());write('source-math.runtime',time.time()-start)
    validate()
if __name__=='__main__':
    try:main()
    except Exception as e:
        event(f'FAIL {type(e).__name__}: {e}');write('standard-validation.exit',1)
        manifest('validation-failed',failure=str(e));raise

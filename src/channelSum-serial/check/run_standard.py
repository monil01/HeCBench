#!/usr/bin/env python3
"""Sole managed original run, with durable completion and automatic full math."""
import hashlib,json,os,pathlib,subprocess,sys,time
SRC=pathlib.Path(__file__).resolve().parents[1];ROOT=SRC.parents[1]
PRIVATE=ROOT/'.porting-state/porting_logs/channelSum-serial';LOG=PRIVATE/'recovery';CAP=LOG/'full'
def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1024*1024):digest.update(chunk)
    return digest.hexdigest()
def write(name,value):(LOG/name).write_text(str(value)+'\n')
def dump(name,value):write(name,json.dumps(value,indent=2))
def event(message):
    line=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+' '+message
    with (LOG/'runner-events.log').open('a') as f:f.write(line+'\n')
    print(line,flush=True)
def sources():
    return sorted(p for p in SRC.rglob('*') if p.is_file() and
      (p.suffix in ['.cpp','.h','.py','.md'] or p.name in ['Makefile','CMakeLists.txt','.gitignore','LICENSE']) and
      not any(x in p.parts for x in ['build','__pycache__']))
def snapshot():
    upstream=json.loads((LOG/'source-audit.json').read_text())['upstream_sha256']
    paths=sources()+[SRC/'main',SRC/'main.o',SRC/'kernels.o',SRC/'reference.o',LOG/'accuracy']+[ROOT/p for p in upstream]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def captured():return {str(p.relative_to(ROOT)):sha(p) for p in sorted(CAP.iterdir()) if p.is_file()}
def freeze_check():
    expected=json.loads((LOG/'freeze-before.json').read_text());current=snapshot()
    dump('freeze-after.json',current);write('freeze-after.exit',0 if expected==current else 1)
    assert expected==current,'frozen source/defaultbinary/oracle/upstream changed'
def manifest(status,**extra):
    data=dict(bench='channelSum',target='serial',driver='codex',source_reference='OMP preferred/CUDA reference and coverage; defined P1 uint32 ring',
      final_status=status,original_command='make -C src/channelSum-serial run -> ./main 224 224 100',
      source_files=[str(p.relative_to(ROOT)) for p in sources()],
      cases=dict(N=[1,4,16,64],C=[32,128,512],W=224,H=224,repeat=100,layouts=['nhwc','nchw']),
      physical_calls=2400,logical_input_visits=573210624000,input_words=2866053120,output_words=10752,
      expected_lossless_capture_bytes=2866097040,source_policy='P1 explicit modulo2^32 accumulation and defined signed decode; no literal original signed-UB/GPUcompiler proof; exact unbounded moments separate',
      gates=str((LOG/'gates.json').relative_to(ROOT)),standard_log=str((LOG/'standard.log').relative_to(ROOT)),
      standard_exit=str((LOG/'standard.exit').relative_to(ROOT)),source_math_log=str((LOG/'source-math.log').relative_to(ROOT)),
      source_math_exit=str((LOG/'source-math.exit').relative_to(ROOT)),validation_exit=str((LOG/'standard-validation.exit').relative_to(ROOT)),
      errors=str((LOG/'errors.md').relative_to(ROOT)),**extra)
    (PRIVATE/'manifest.json').write_text(json.dumps(data,indent=2)+'\n')
def track():
    rows=[]
    def visit(pid,depth):
        try:
            p=pathlib.Path('/proc')/str(pid);cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode().strip()
            rows.append(dict(pid=pid,depth=depth,command=cmd))
            if cmd=='./main 224 224 100':write('native.pid',pid)
            for c in (p/'task'/str(pid)/'children').read_text().split():visit(int(c),depth+1)
        except (FileNotFoundError,ProcessLookupError):pass
    visit(os.getpid(),0);dump('standard-processes.json',rows)
def validate():
    for name in ['standard.exit','source-math.exit','gates.exit']:assert (LOG/name).read_text().strip()=='0',name
    text=(LOG/'standard.log').read_text()
    assert text.count('Verification PASS for channel sum')==24 and 'FAIL' not in text
    assert text.count('Average time of channel sum (')==24
    assert text.count('W=224 H=224)')==12
    old=json.loads((LOG/'capture-before-math.json').read_text());assert captured()==old and len(old)==36,'capture checksum/set changed'
    size=sum(p.stat().st_size for p in CAP.iterdir());assert size==2866097040,'capture not full exact size'
    math=(LOG/'source-math.log').read_text()
    assert 'PASS full actual sourceCPU + independent wide/histogram/ring math inputs=2866053120 output_words=10752' in math
    gates=json.loads((LOG/'gates.json').read_text());assert len(gates)==53 and all(g['exit']==g['expected_exit'] for g in gates)
    freeze_check()
    result=dict(status='PASS-under-explicit-P1-word-policy',standard_exit=0,source_math_exit=0,freeze_exit=0,gates=53,
      runtime_s=float((LOG/'standard.runtime').read_text()),math_runtime_s=float((LOG/'source-math.runtime').read_text()),
      input_words=2866053120,output_words=10752,capture_bytes=size,capture_sha256=old,
      actual_wide_and_word_report=math.splitlines()[-1],
      limitations='Word output exact modulo2^32, NOT unbounded signed32 moments or literal undefined-C++/GPUcompiler parity')
    dump('standard-validation.json',result);write('standard-validation.exit',0)
    manifest('standard-pass-under-documented-P1-word-policy',validation=result)
    event('actual native/sourceCPU/independent-wide-and-word/capture/freeze gates closed')
def main():
    LOG.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:]==['--verify']:
        if not all((LOG/p).exists() and (LOG/p).read_text().strip()=='0' for p in ['standard.exit','source-math.exit']):raise SystemExit('Not complete; preserving inflight state')
        validate();return
    if sys.argv[1:]:raise SystemExit('usage run_standard.py [--verify]')
    try:
        with (LOG/'standard.started').open('x') as f:f.write(json.dumps(dict(runner_pid=os.getpid(),start_epoch=time.time()))+'\n')
    except FileExistsError:raise SystemExit('Refusing duplicate full native')
    assert (LOG/'gates.exit').read_text().strip()=='0'
    CAP.mkdir(exist_ok=False);initial=snapshot();dump('freeze-before.json',initial)
    write('freeze-before.sha256','\n'.join(h+'  '+p for p,h in initial.items()))
    manifest('standard-in-progress-source-frozen',runner_pid=os.getpid(),pending=['actual original native exit0','full actual sourceCPU and independent wide/word math','checksum/frozen validation'])
    start=time.time();write('standard.start-epoch',start);event('launch sole original ./main224 224100 via make run')
    cmd=['/usr/bin/time','-v','-o',str(LOG/'standard.time'),'make','run'];dump('standard.command.json',cmd)
    with (LOG/'standard.log').open('wb') as f:
        job=subprocess.Popen(cmd,cwd=SRC,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'CHANNEL_SUM_CAPTURE_DIR':str(CAP)})
        write('standard.pid',job.pid)
        for _ in range(20):
            track()
            if (LOG/'native.pid').exists() or job.poll() is not None:break
            time.sleep(0.1)
        result=job.wait()
    write('standard.exit',result);write('standard.end-epoch',time.time());write('standard.runtime',time.time()-start)
    event(f'original actual exit{result}, elapsed{time.time()-start:.3f}s');assert result==0,'native failed'
    freeze_check();event('checksum complete actual captures before full math');dump('capture-before-math.json',captured())
    begin=time.time();write('source-math.start-epoch',begin)
    cmd=[str(LOG/'accuracy'),str(CAP),'224','224','100'];dump('source-math.command.json',cmd)
    with (LOG/'source-math.log').open('wb') as f:
        job=subprocess.Popen(cmd,cwd=SRC,stdout=f,stderr=subprocess.STDOUT);write('source-math.pid',job.pid);result=job.wait()
    write('source-math.exit',result);write('source-math.end-epoch',time.time());write('source-math.runtime',time.time()-begin)
    event(f'full actual sourceCPU/independent math exit{result}, elapsed{time.time()-begin:.3f}s');validate()
if __name__=='__main__':
    try:main()
    except Exception as e:
        event(f'FAIL {type(e).__name__}: {e}');write('standard-validation.exit',1);manifest('validation-failed',failure=str(e));raise

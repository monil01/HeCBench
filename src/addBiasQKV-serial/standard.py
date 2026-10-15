#!/usr/bin/env python3
"""Sole foreground original-native lifecycle; durable real exit receipts."""
import pathlib, os, sys, subprocess, time, json, hashlib, shutil
ROOT=pathlib.Path(__file__).resolve().parents[2]
SRC=ROOT/'src/addBiasQKV-serial';P=ROOT/'.porting-state/porting_logs/addBiasQKV-serial';R=P/'recovery'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,value):(R/name).write_text(json.dumps(value,indent=2)+'\n')
def freeze_check():
    bad=[p for p,h in frozen.items() if sha(ROOT/p)!=h]
    write('frozen-validation.json',{'mismatches':bad,'checked':len(frozen),'time':time.time()})
    (R/'frozen-validation.exit').write_text(('1' if bad else '0')+'\n')
    if bad:raise RuntimeError('frozen hash mismatch '+repr(bad))
def run(name,command,env=None):
    start=time.time();e=os.environ.copy();e.update(env or {})
    with (R/(name+'.log')).open('wb') as f:
        process=subprocess.Popen([str(x) for x in command],cwd=ROOT,env=e,stdout=f,stderr=subprocess.STDOUT)
        write(name+'-process.json',{'pid':process.pid,'parent':os.getpid(),'command':[str(x) for x in command],'cwd':str(ROOT),'env':env or {},'start':start})
        print(name,'PID',process.pid,flush=True)
        if name=='make-standard':
            for _ in range(100):
                path=pathlib.Path('/proc')/str(process.pid)/'task'/str(process.pid)/'children'
                children=path.read_text().split() if path.exists() else []
                if children:
                    write('native-process.json',{'make_pid':process.pid,'native_pids':[int(x) for x in children],'observed':time.time()});break
                time.sleep(.01)
        code=process.wait()
    (R/(name+'.exit')).write_text(str(code)+'\n')
    write(name+'-runtime.json',{'elapsed_s':time.time()-start,'exit':code,'start':start,'end':time.time()})
    if name=='make-standard':(R/'standard.exit').write_text(str(code)+'\n')
    if code:raise RuntimeError(name+' actual exit '+str(code))
    return time.time()-start
try:
    assert (R/'prerequisites.exit').read_text().strip()=='0'
    free=shutil.disk_usage(P).free
    owned=sum(p.stat().st_size for base in [SRC,P] for p in base.rglob('*') if p.is_file())
    assert owned+113255520<=200000000,(owned,'budget')
    assert free-113255520>=int(5.5*1024**3),'PRNA +2GiB headroom'
    with (R/'standard-start.json').open('x') as f:
        json.dump({'runner_pid':os.getpid(),'start':time.time(),'command':['make','-C',str(SRC),'run'],'original_argv':[],
          'workload':[8,1024,768,12,1000],'expected_calls':2000,'expected_words':37748736000,
          'owned_prelaunch':owned,'free_prelaunch':free},f,indent=2)
    files=[p for p in SRC.iterdir() if p.is_file() and p.suffix!='.o']
    files += list(SRC.glob('*.o'))+[R/'accuracy',R/'san-main',R/'san-accuracy',R/'cmake/addBiasQKV-serial',R/'cmake/addBiasQKV-accuracy',R/'parent/owned/addBiasQKV-serial']
    files += [p for p in (ROOT/'src/addBiasQKV-cuda').iterdir() if p.is_file()]
    frozen={str(p.relative_to(ROOT)):sha(p) for p in files}
    write('frozen-sha256.json',frozen);freeze_check()
    elapsed=run('make-standard',['make','-C',SRC,'run'],{'ADDBIAS_CAPTURE':str(R/'standard.bin')})
    freeze_check()
    log=(R/'make-standard.log').read_text()
    assert '\nPASS\n' in log and 'FAIL' not in log
    assert 'Actual calls=2000 lanes=9437184000 words=37748736000 mismatches=0' in log
    assert (R/'standard.bin').stat().st_size==113255520
    run('make-source-math',[R/'accuracy',R/'standard.bin'])
    run('cmake-source-math',[R/'cmake/addBiasQKV-accuracy',R/'standard.bin'])
    run('san-source-math',[R/'san-accuracy',R/'standard.bin'],{'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'})
    freeze_check()
    write('artifact-sha256.json',{'standard.bin':sha(R/'standard.bin')})
    write('standard-complete.json',{'original_make_exit':0,'runtime_s':elapsed,'actual_capture_size':113255520,'capture_sha256':sha(R/'standard.bin'),'calls':2000,'lanes':9437184000,'words':37748736000,'CMake_full1000_native':False,'fullactual_Make_CMake_SAN_checkers':True})
    (R/'standard-validation.exit').write_text('0\n');(R/'lifecycle.exit').write_text('0\n')
except Exception as error:
    write('lifecycle-error.json',{'error':repr(error),'time':time.time()})
    (R/'lifecycle.exit').write_text('1\n')
    if (R/'standard.exit').exists():(R/'standard-validation.exit').write_text('1\n')
    raise

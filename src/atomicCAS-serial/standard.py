"""Managed foreground original standards, sequential Make then CMake; no detach."""
import pathlib, subprocess, os, sys, json, time, hashlib
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1]
log=root/'.porting-state/porting_logs/atomicCAS-serial/recovery'
start=time.time()
def failed(kind,value,tb):
    (log/'lifecycle.exit').write_text('1\n')
    sys.__excepthook__(kind,value,tb)
sys.excepthook=failed
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if (log/'standard-start.json').exists():raise SystemExit('Refuse duplicate standard: durable start already exists')
gates=json.loads((log/'gates.json').read_text())
assert len(gates)>=50 and all(x['exit']==x['expected'] for x in gates)
assert (log/'check-iteration3.log').read_text().startswith('PASS')
files=sorted(p for p in src.iterdir() if p.is_file() and p.suffix not in ['.o'] and p.name!='main')
files += [src/'main',src/'main.o',src/'kernels.o',src/'cas.o',log/'cmake/main',log/'accuracy',log/'literal.cpp']
files += [root/'src/atomicCAS-cuda'/n for n in ['main.cu','kernels.h','Makefile','CMakeLists.txt']]
freeze={str(p.relative_to(root)):digest(p) for p in files}
(log/'frozen-sha256.json').write_text(json.dumps(freeze,indent=2)+'\n')
(log/'standard-start.json').write_text(json.dumps({'pid':os.getpid(),'start_unix':start,'state':'original-standard-in-progress','commands':[['make','run'],[str(log/'cmake/main'),'10000']],'capture_bytes_each':752},indent=2)+'\n')
def frozen():
    bad=[p for p,h in freeze.items() if digest(root/p)!=h]
    (log/'frozen-validation.exit').write_text('1\n' if bad else '0\n')
    if bad:raise RuntimeError('Frozen files changed: '+repr(bad))
def call(name,args,cwd=root,env=None):
    e=os.environ.copy();e.update(env or {});t=time.time()
    with (log/(name+'.log')).open('wb') as f:
        p=subprocess.Popen([str(x) for x in args],cwd=cwd,env=e,stdout=f,stderr=subprocess.STDOUT)
        (log/(name+'-process.json')).write_text(json.dumps({'pid':p.pid,'parent_pid':os.getpid(),'command':[str(x) for x in args],'cwd':str(cwd),'start_unix':t,'environment':env or {}},indent=2)+'\n')
        rc=p.wait()
    (log/(name+'.exit')).write_text(str(rc)+'\n')
    (log/(name+'-runtime.json')).write_text(json.dumps({'elapsed_seconds':time.time()-t,'exit':rc})+'\n')
    if rc:raise RuntimeError(name+' exit '+str(rc))
for mode in ['make','cmake']:
    frozen()
    command=['make','run'] if mode=='make' else [log/'cmake/main','10000']
    call(mode+'-standard',command,src,{'ATOMIC_CAS_CAPTURE':str(log/(mode+'-standard.bin'))})
    text=(log/(mode+'-standard.log')).read_text()
    assert text.count('Average execution time:')==9 and '\nPASS\n' in text
    call(mode+'-standard-validation',[log/'accuracy',log/(mode+'-standard.bin')])
    frozen()
(log/'standard.exit').write_text('0\n')
(log/'standard-validation.exit').write_text('0\n')
(log/'standard-complete.json').write_text(json.dumps({'state':'standard-pass','elapsed_seconds':time.time()-start,'make_capture_sha256':digest(log/'make-standard.bin'),'cmake_capture_sha256':digest(log/'cmake-standard.bin')},indent=2)+'\n')
(log/'lifecycle.exit').write_text('0\n')
print('PASS both original 10000 standards, full source replay, independent math, unchanged freeze',flush=True)

"""Foreground sequential original Make/CMake 100 calls, once per build."""
import pathlib,subprocess,os,sys,json,time,hashlib,shutil
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1]
log=root/'.porting-state/porting_logs/zeropoint-serial/recovery'
if (log/'standard-start.json').exists():raise SystemExit('Refuse duplicate original standard: start marker already exists')
def failed(t,v,b):
 (log/'lifecycle.exit').write_text('1\n');sys.__excepthook__(t,v,b)
sys.excepthook=failed
g=json.loads((log/'gates.json').read_text());assert len(g)==67 and all(x['exit']==x['expected'] for x in g)
assert (log/'check-iteration1.log').read_text().startswith('PASS 67')
data=log/'actual-fields.bin';assert data.stat().st_size==240000032
used=sum(p.stat().st_size for parent in [src,log] for p in parent.rglob('*') if p.is_file())
free=shutil.disk_usage(root).free
assert used<400000000 and free>int(4.5*1024**3)
(log/'standard-disk-preflight.json').write_text(json.dumps({'owned_total_bytes':used,'budget_bytes':400000000,'free_bytes':free,'PRNA_reserve_bytes':int(3.5*1024**3),'additional_raw_files_bytes':0},indent=2)+'\n')
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while True:
   b=f.read(1048576)
   if not b:break
   h.update(b)
 return h.hexdigest()
files=sorted(p for p in src.iterdir() if p.is_file())
files += [log/'cmake/main',log/'accuracy',log/'literal.cpp',data]
files += [root/'src/zeropoint-omp'/n for n in ['main.cpp','Makefile','Makefile.aomp','Makefile.nvc','CMakeLists.txt','LICENSE']]
files += [root/'src/zeropoint-cuda'/n for n in ['main.cu','reference.h','Makefile','CMakeLists.txt','LICENSE']]
freeze={str(p.relative_to(root)):digest(p) for p in files}
(log/'frozen-sha256.json').write_text(json.dumps(freeze,indent=2)+'\n')
start=time.time()
(log/'standard-start.json').write_text(json.dumps({'pid':os.getpid(),'start_unix':start,'state':'original-standard-in-progress','original_argv':[10000000,100],'full_actual_bits_file':str(data),'raw_sha256':digest(data),'Make_then_CMake':True},indent=2)+'\n')
def frozen():
 bad=[p for p,h in freeze.items() if digest(root/p)!=h]
 (log/'frozen-validation.exit').write_text('1\n' if bad else '0\n')
 if bad:raise RuntimeError('Frozen changes '+repr(bad))
def call(name,args,cwd=root,env=None):
 e=os.environ.copy();e.update(env or {});t=time.time()
 with (log/(name+'.log')).open('wb') as f:
  p=subprocess.Popen([str(x) for x in args],cwd=cwd,env=e,stdout=f,stderr=subprocess.STDOUT)
  (log/(name+'-process.json')).write_text(json.dumps({'pid':p.pid,'runner_pid':os.getpid(),'command':[str(x) for x in args],'cwd':str(cwd),'environment':env or {},'start_unix':t},indent=2)+'\n')
  rc=p.wait()
 (log/(name+'.exit')).write_text(str(rc)+'\n')
 (log/(name+'-runtime.json')).write_text(json.dumps({'exit':rc,'elapsed_seconds':time.time()-t})+'\n')
 if rc:raise RuntimeError(name+' failed exit '+str(rc))
for mode in ['make','cmake']:
 frozen();cmd=['make','run'] if mode=='make' else [log/'cmake/main','10000000','100']
 call(mode+'-standard',cmd,src,{'ZEROPOINT_COMPARE':str(data)})
 text=(log/(mode+'-standard.log')).read_text()
 assert '\nPASS\n' in text and 'Complete six-field compare: PASS; bytes=240000032' in text
 call(mode+'-standard-validation',[log/'accuracy',data])
 frozen()
for name in ['standard','standard-validation','lifecycle']:(log/(name+'.exit')).write_text('0\n')
(log/'standard-complete.json').write_text(json.dumps({'state':'standard-pass-generated-domain','elapsed_seconds':time.time()-start,'actual_fields_sha256':digest(data),'actual_fields_bytes':data.stat().st_size,'full_comparison_each_build_bytes':240000032,'known_source_limits':'Extreme overflow/subnormal endpoint error ties retained; no arbitrary-input universal physical correctness claim'},indent=2)+'\n')
print('PASS both original 10000000/100 standards, complete actual-bit comparisons, full source/independent math, frozen hashes',flush=True)

"""Once-guarded, sequential original Make/CMake 1000, managed foreground only."""
import pathlib,subprocess,os,sys,json,time,hashlib,shutil
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1]
log=root/'.porting-state/porting_logs/coordinates-serial/recovery'
if (log/'standard-start.json').exists():raise SystemExit('Refuse duplicate standard start; inspect frozen job/receipts')
def failed(t,v,b):
 (log/'lifecycle.exit').write_text('1\n');sys.__excepthook__(t,v,b)
sys.excepthook=failed
g=json.loads((log/'gates.json').read_text());assert len(g)==74 and all(x['exit']==x['expected'] for x in g)
assert (log/'check-iteration1.log').read_text().startswith('PASS 74')
for suffix,bytes in [('f64',480000032),('f32',240000032)]:assert (log/('actual.'+suffix+'.bin')).stat().st_size==bytes
used=sum(p.stat().st_size for parent in [src,log] for p in parent.rglob('*') if p.is_file());free=shutil.disk_usage(root).free
assert used<1000000000 and free>int(4.5*1024**3)
(log/'standard-disk-preflight.json').write_text(json.dumps({'owned_total_bytes':used,'budget_bytes':1000000000,'free_bytes':free,'PRNA_exclusive_reserve_bytes':int(3.5*1024**3),'additional_raw_copies_bytes':0},indent=2)+'\n')
start=time.time()
with (log/'standard-start.json').open('x') as f:json.dump({'runner_pid':os.getpid(),'start_unix':start,'state':'original-standard-in-progress','argv':[10000000,1000],'order':'Make FP64 -> FP32 -> full actual source/math -> CMake FP64 -> FP32 -> full source/math','source_frozen':True},f,indent=2)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while True:
   b=f.read(1048576)
   if not b:break
   h.update(b)
 return h.hexdigest()
files=sorted(p for p in src.iterdir() if p.is_file())
files += [log/'cmake/coordinates-serial',log/'accuracy',log/'actual.f64.bin',log/'actual.f32.bin']
files += [root/'src/coordinates-cuda'/n for n in ['main.cu','utils.hpp','Makefile','CMakeLists.txt']]
freeze={str(p.relative_to(root)):digest(p) for p in files}
(log/'frozen-sha256.json').write_text(json.dumps(freeze,indent=2)+'\n')
def frozen():
 bad=[p for p,h in freeze.items() if digest(root/p)!=h]
 (log/'frozen-validation.exit').write_text('1\n' if bad else '0\n')
 if bad:raise RuntimeError('Frozen files changed '+repr(bad))
def call(name,args,cwd=root,env=None):
 e=os.environ.copy();e.update(env or {});t=time.time()
 with (log/(name+'.log')).open('wb') as f:
  p=subprocess.Popen([str(x) for x in args],cwd=cwd,env=e,stdout=f,stderr=subprocess.STDOUT)
  record={'pid':p.pid,'runner_pid':os.getpid(),'command':[str(x) for x in args],'cwd':str(cwd),'environment':env or {},'start_unix':t}
  if name=='make-standard':
   for unused in range(100):
    children=pathlib.Path('/proc/'+str(p.pid)+'/task/'+str(p.pid)+'/children')
    if children.exists():
     for child in children.read_text().split():
      try:
       if pathlib.Path('/proc/'+child+'/cwd').resolve()==src and pathlib.Path('/proc/'+child+'/exe').resolve()==src/'main':record['native_pid']=int(child)
      except FileNotFoundError:pass
    if 'native_pid' in record:break
    time.sleep(0.01)
  (log/(name+'-process.json')).write_text(json.dumps(record,indent=2)+'\n')
  rc=p.wait()
 (log/(name+'.exit')).write_text(str(rc)+'\n')
 (log/(name+'-runtime.json')).write_text(json.dumps({'exit':rc,'elapsed_seconds':time.time()-t})+'\n')
 if rc:raise RuntimeError(name+' exit '+str(rc))
for mode in ['make','cmake']:
 frozen();cmd=['make','run'] if mode=='make' else [log/'cmake/coordinates-serial','10000000','1000']
 call(mode+'-standard',cmd,src,{'COORDINATES_COMPARE':str(log/'actual')})
 text=(log/(mode+'-standard.log')).read_text()
 assert text.count('\nPASS\n')==2 and text.count('Average execution time of device transform:')==2 and text.count('Average execution time of host transform:')==2
 assert 'Complete FP64 compare: PASS; bytes=480000032' in text and 'Complete FP32 compare: PASS; bytes=240000032' in text
 assert 'Complete source input/output copy equality: PASS; bytes=320000000' in text and 'Complete source input/output copy equality: PASS; bytes=160000000' in text
 call(mode+'-standard-validation',[log/'accuracy',log/'actual.f64.bin',log/'actual.f32.bin'])
 frozen()
for n in ['standard','standard-validation','lifecycle']:(log/(n+'.exit')).write_text('0\n')
(log/'standard-complete.json').write_text(json.dumps({'state':'standard-pass-actual-integer-domain','elapsed_seconds':time.time()-start,'f64_sha256':digest(log/'actual.f64.bin'),'f32_sha256':digest(log/'actual.f32.bin'),'each_native_complete_compared_bytes':720000064,'native_calls_per_type':1000,'host_calls_per_type':10,'physical_tolerance_km':0.001},indent=2)+'\n')
print('PASS both original 10000000/1000 native standards, every actual bit/source/physical/RNG, frozen hashes',flush=True)

"""ONE original Make only; CMake/SAN full capture checks, no duplicate-hours run."""
import pathlib,subprocess,os,sys,json,time,hashlib,shutil
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1]
log=root/'.porting-state/porting_logs/blockScan-serial/recovery'
if (log/'standard-start.json').exists():raise SystemExit('Refuse duplicate original start; inspect frozen managed job/receipts')
def failed(t,v,b):
 (log/'lifecycle.exit').write_text('1\n')
 if (log/'standard.exit').exists() and (log/'standard.exit').read_text().strip()=='0':(log/'standard-validation.exit').write_text('1\n')
 sys.__excepthook__(t,v,b)
sys.excepthook=failed
g=json.loads((log/'gates.json').read_text());assert len(g)==78 and all(x['exit']==x['expected'] for x in g)
assert (log/'check-iteration1.log').read_text().startswith('PASS 78')
used=sum(p.stat().st_size for parent in [src,log] for p in parent.rglob('*') if p.is_file());free=shutil.disk_usage(root).free
assert used+518608<100000000 and free>int(4.5*1024**3)
(log/'standard-disk-preflight.json').write_text(json.dumps({'owned_current_bytes':used,'forecast_final_bytes':used+518608,'budget_bytes':100000000,'free_bytes':free,'PRNA_exclusive_reserve_bytes':int(3.5*1024**3)},indent=2)+'\n')
start=time.time()
with (log/'standard-start.json').open('x') as f:json.dump({'runner_pid':os.getpid(),'start_unix':start,'state':'original-standard-in-progress','argv':[2227104,100],'cases':18,'warmups_per_case':100,'timed_calls_per_case':100,'expected_actual_kernel_calls':3600,'expected_actual_block_steps':8017574400,'expected_input_item_visits':8210796185600,'CMake_full_native_launched':False,'CMake_policy':'bounded native plus all final actual capture checker, no second multi-hour native'},f,indent=2)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
files=sorted(p for p in src.iterdir() if p.is_file())
files += [log/'accuracy',log/'san-accuracy',log/'cmake/main',log/'cmake/blockScan-accuracy']
files += [root/'src/blockScan-cuda'/n for n in ['main.cu','Makefile','CMakeLists.txt']]
freeze={str(p.relative_to(root)):digest(p) for p in files}
(log/'frozen-sha256.json').write_text(json.dumps(freeze,indent=2)+'\n')
def frozen():
 bad=[p for p,h in freeze.items() if digest(root/p)!=h]
 (log/'frozen-validation.exit').write_text('1\n' if bad else '0\n')
 if bad:raise RuntimeError('Frozen changes '+repr(bad))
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
  (log/(name+'-process.json')).write_text(json.dumps(record,indent=2)+'\n');rc=p.wait()
 (log/(name+'.exit')).write_text(str(rc)+'\n')
 (log/(name+'-runtime.json')).write_text(json.dumps({'exit':rc,'elapsed_seconds':time.time()-t})+'\n')
 if name=='make-standard':(log/'standard.exit').write_text(str(rc)+'\n')
 if rc:raise RuntimeError(name+' failed exit '+str(rc))
frozen()
call('make-standard',['make','run'],src,{'BLOCKSCAN_CAPTURE':str(log/'standard.bin')})
text=(log/'make-standard.log').read_text()
assert text.count('Output items: PASS')==18 and text.count('Aggregate: PASS')==18 and 'FAIL' not in text
assert text.count('Average kernel time:')==18 and text.count('Average million items / sec:')==18
assert 'Completed actual block steps: 8017574400' in text and 'Completed actual kernel calls: 3600' in text
assert (log/'standard.bin').stat().st_size==518608
frozen()
call('make-source-math',[log/'accuracy',log/'standard.bin'])
call('cmake-source-math',[log/'cmake/blockScan-accuracy',log/'standard.bin'])
call('san-source-math',[log/'san-accuracy',log/'standard.bin'],env={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'})
frozen()
for name in ['standard-validation','lifecycle']:(log/(name+'.exit')).write_text('0\n')
(log/'standard-complete.json').write_text(json.dumps({'state':'standard-pass-canonical-public-api','elapsed_seconds':time.time()-start,'actual_capture_bytes':518608,'actual_capture_sha256':digest(log/'standard.bin'),'actual_kernel_calls':3600,'actual_block_steps':8017574400,'input_item_visits':8210796185600,'CMake_full_native':False,'CMake_bounded_and_actual_capture_validation':'PASS'},indent=2)+'\n')
print('PASS sole original2227104/100 full native, actual phase/source/math/CMake/SAN checks and frozen hashes',flush=True)

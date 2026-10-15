"""Prerequisites; NEVER run original 1000. Stop on real physical-quality failure."""
import pathlib,subprocess,os,sys,json,time,shutil
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1];log=root/'.porting-state/porting_logs/coordinates-serial/recovery';log.mkdir(parents=True,exist_ok=True)
receipts=[]
def run(name,args,expected=0,env=None):
 t=time.time();e=os.environ.copy();e.update(env or {})
 with (log/(name+'.log')).open('wb') as f:p=subprocess.run([str(x) for x in args],cwd=root,env=e,stdout=f,stderr=subprocess.STDOUT)
 (log/(name+'.exit')).write_text(str(p.returncode)+'\n')
 receipts.append(dict(name=name,command=[str(x) for x in args],exit=p.returncode,expected=expected,environment=env or {},elapsed=time.time()-t))
 (log/'gates.json').write_text(json.dumps(receipts,indent=2)+'\n')
 if p.returncode!=expected:raise RuntimeError(name+' unexpected exit '+str(p.returncode)+'; no original1000 permitted')
flags=['g++','-O3','-std=c++17','-Wall','-Wextra','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto','-I',src]
prod=[src/n for n in ['main.cpp','transform.cpp','element.cpp','reference.cpp','capture.cpp']]
ac=[src/'accuracy.cpp',src/'source_control.cpp',src/'element.cpp']
run('make-build',['make','-C',src,'-j2'])
run('audit',[sys.executable,src/'audit.py'])
run('accuracy-build',flags+ac+['-o',log/'accuracy'])
run('fixtures',[log/'accuracy'])
for n in [1,255,256,257,513]:
 prefix=log/('bounded-'+str(n))
 run('bounded-'+str(n),[src/'main',str(n),'3'],env={'COORDINATES_CAPTURE':str(prefix)})
 run('bounded-math-'+str(n),[log/'accuracy',str(prefix)+'.f64.bin',str(prefix)+'.f32.bin'])
run('cmake-configure',['cmake','-S',src,'-B',log/'cmake','-DCMAKE_BUILD_TYPE=Release'])
run('cmake-build',['cmake','--build',log/'cmake','-j2'])
run('cmake-bounded',[log/'cmake/coordinates-serial','513','3'],env={'COORDINATES_COMPARE':str(log/'bounded-513')})
san=['g++','-O1','-g','-std=c++17','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie','-I',src]
se={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
run('san-build',san+prod+['-o',log/'san-main'])
run('san-bounded',[log/'san-main','513','3'],env=se|{'COORDINATES_COMPARE':str(log/'bounded-513')})
run('san-accuracy-build',san+ac+['-o',log/'san-accuracy'])
run('san-math-bounded',[log/'san-accuracy',log/'bounded-513.f64.bin',log/'bounded-513.f32.bin'],env=se)
for i,args in enumerate([[],['1'],['1','1','x'],['0','1'],['-1','1'],['1','0'],['1','-1'],['x','1'],['1','x'],['','1'],['2147483648','1'],['1','2147483648'],['1x','1']]):run('cli-'+str(i),[src/'main']+args,1)
run('open-guard',[src/'main','3','1'],1,{'COORDINATES_CAPTURE':str(log/'absent/no')})
run('missing-compare',[src/'main','3','1'],1,{'COORDINATES_COMPARE':str(log/'absent/no')})
run('conflict-guard',[src/'main','3','1'],1,{'COORDINATES_CAPTURE':'bad','COORDINATES_COMPARE':'bad'})
run('shape-compare',[src/'main','1','1'],1,{'COORDINATES_COMPARE':str(log/'bounded-513')})
run('guard-build',flags+prod+[src/'guards.cpp','-Wl,--wrap=_Znwm,--wrap=fwrite,--wrap=fclose','-o',log/'guard-main'])
for i in range(1,11):run('alloc-'+str(i),[log/'guard-main','3','1'],1,{'FAIL_ALLOC':str(i)})
for kind in ['WRITE','CLOSE']:run('io-'+kind,[log/'guard-main','3','1'],1,{'FAIL_'+kind:'1','COORDINATES_CAPTURE':str(log/('failed-'+kind))})
for ty,stride in [('f64',16),('f32',8)]:
 data=(log/('bounded-513.'+ty+'.bin')).read_bytes()
 for j,offset in enumerate([0,8,16,24,32,32+513*stride,32+1026*stride]):
  d=bytearray(data);d[offset]^=1;p=log/('corrupt-'+ty+'-'+str(j)+'.bin');p.write_bytes(d)
  paths=[log/'bounded-513.f64.bin',log/'bounded-513.f32.bin'];paths[0 if ty=='f64' else 1]=p
  run('corrupt-'+ty+'-'+str(j),[log/'accuracy']+paths,1)
 for label,d in [('short',data[:-1]),('trailing',data+b'x')]:
  p=log/(label+'-'+ty+'.bin');p.write_bytes(d);paths=[log/'bounded-513.f64.bin',log/'bounded-513.f32.bin'];paths[0 if ty=='f64' else 1]=p
  run(label+'-'+ty,[log/'accuracy']+paths,1)
run('swapped-types',[log/'accuracy',log/'bounded-513.f32.bin',log/'bounded-513.f64.bin'],1)
used=sum(p.stat().st_size for parent in [src,log] for p in parent.rglob('*') if p.is_file());free=shutil.disk_usage(root).free
forecast=used+720000064
assert forecast<1000000000 and free>720000064+int(4.5*1024**3)
(log/'disk-preflight.json').write_text(json.dumps({'free_bytes':free,'owned_bytes_before':used,'owned_forecast_bytes':forecast,'budget_bytes':1000000000,'PRNA_exclusive_reserve_bytes':int(3.5*1024**3),'plan':'480000032-byte f64 +240000032-byte f32, complete input/output/reference, later builds compare all actual bits no second copies'},indent=2)+'\n')
if (log/'actual.f64.bin').exists() or (log/'actual.f32.bin').exists():raise RuntimeError('Refuse duplicate full diagnostic capture; preserve existing artifacts')
run('fullshape-one',[src/'main','10000000','1'],env={'COORDINATES_CAPTURE':str(log/'actual')})
run('fullshape-one-math',[log/'accuracy',log/'actual.f64.bin',log/'actual.f32.bin'])
run('san-actual',[log/'san-main','10000000','1'],env=se|{'COORDINATES_COMPARE':str(log/'actual')})
run('san-fullartifact',[log/'san-accuracy',log/'actual.f64.bin',log/'actual.f32.bin'],env=se)
print('PASS',len(receipts),'prerequisite gates; actual strict physical LD/source/RNG passed both types. Original1000 NOT started')

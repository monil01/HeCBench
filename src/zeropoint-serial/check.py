"""Prerequisites only. Never launch the original 100 physical calls."""
import pathlib,subprocess,os,sys,json,time,shutil,struct
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1]
log=root/'.porting-state/porting_logs/zeropoint-serial/recovery';log.mkdir(parents=True,exist_ok=True)
receipts=[]
def run(name,args,expected=0,env=None):
 e=os.environ.copy();e.update(env or {});t=time.time()
 with (log/(name+'.log')).open('wb') as f:r=subprocess.run([str(x) for x in args],cwd=root,env=e,stdout=f,stderr=subprocess.STDOUT)
 (log/(name+'.exit')).write_text(str(r.returncode)+'\n')
 receipts.append(dict(name=name,command=[str(x) for x in args],environment=env or {},exit=r.returncode,expected=expected,elapsed=time.time()-t))
 (log/'gates.json').write_text(json.dumps(receipts,indent=2)+'\n')
 if r.returncode!=expected:raise RuntimeError(name+' unexpected exit '+str(r.returncode))
flags=['g++','-O3','-std=c++17','-Wall','-Wextra','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto','-I',src]
run('make-build',['make','-C',src,'-j2'])
run('audit',[sys.executable,src/'audit.py'])
run('source-adapter',[sys.executable,src/'source_control.py',log/'literal.cpp'])
run('overload-build',flags+[src/'overloads.cpp','-o',log/'overloads'])
run('overloads',[log/'overloads'])
ac=[src/'accuracy.cpp',log/'literal.cpp',src/'kernel.cpp',src/'reference.cpp']
run('accuracy-build',flags+ac+['-o',log/'accuracy'])
run('fixtures',[log/'accuracy'])
for n in [1,255,256,257,513]:
 p=log/('bounded-'+str(n)+'.bin')
 run('bounded-'+str(n),[src/'main',str(n),'3'],env={'ZEROPOINT_CAPTURE':str(p)})
 run('bounded-math-'+str(n),[log/'accuracy',p])
run('cmake-configure',['cmake','-S',src,'-B',log/'cmake','-DCMAKE_BUILD_TYPE=Release'])
run('cmake-build',['cmake','--build',log/'cmake','-j2'])
run('cmake-bounded',[log/'cmake/main','513','3'],env={'ZEROPOINT_COMPARE':str(log/'bounded-513.bin')})
san=['g++','-O1','-g','-std=c++17','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie','-I',src]
se={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
prod=[src/n for n in ['main.cpp','kernel.cpp','reference.cpp','capture.cpp']]
run('san-build',san+prod+['-o',log/'san-main'])
run('san-bounded',[log/'san-main','513','3'],env=se|{'ZEROPOINT_COMPARE':str(log/'bounded-513.bin')})
run('san-math-build',san+ac+['-o',log/'san-accuracy'])
run('san-fixtures',[log/'san-accuracy',log/'bounded-513.bin'],env=se)
for i,args in enumerate([[],['1'],['1','1','x'],['0','1'],['-1','1'],['1','0'],['1','-1'],['x','1'],['1','x'],['','1'],['2147483648','1'],['1','2147483648'],['1x','1']]):
 run('cli-'+str(i),[src/'main']+args,1)
run('capture-open',[src/'main','3','1'],1,{'ZEROPOINT_CAPTURE':str(log/'absent/no.bin')})
run('compare-missing',[src/'main','3','1'],1,{'ZEROPOINT_COMPARE':str(log/'absent/no.bin')})
run('capture-conflict',[src/'main','3','1'],1,{'ZEROPOINT_CAPTURE':'bad','ZEROPOINT_COMPARE':'bad'})
run('compare-shape',[src/'main','1','1'],1,{'ZEROPOINT_COMPARE':str(log/'bounded-513.bin')})
run('guard-build',flags+prod+[src/'guards.cpp','-Wl,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-o',log/'guard-main'])
for i in range(1,7):run('alloc-'+str(i),[log/'guard-main','3','1'],1,{'FAIL_ALLOC':str(i)})
for kind in ['WRITE','CLOSE']:run('io-'+kind,[log/'guard-main','3','1'],1,{'FAIL_'+kind:'1','ZEROPOINT_CAPTURE':str(log/('failed-'+kind+'.bin'))})
run('rounding-guard',[log/'guard-main','3','1'],1,{'FAIL_ROUND':'1'})
data=(log/'bounded-513.bin').read_bytes()
for i,offset in enumerate([0,8,16,24,32,32+513*4,32+513*8,32+513*12,32+513*16,32+513*20]):
 d=bytearray(data);d[offset]^=1;p=log/('corrupt-'+str(i)+'.bin');p.write_bytes(d)
 run('corrupt-'+str(i),[log/'accuracy',p],1)
for name,d in [('short',data[:-1]),('trailing',data+b'x')]:
 p=log/(name+'.bin');p.write_bytes(d);run(name,[log/'accuracy',p],1)
run('compare-content',[src/'main','513','1'],1,{'ZEROPOINT_COMPARE':str(log/'corrupt-4.bin')})
# Concrete allocation preflight: one complete six-field file only. Preserve
# exclusive PRNA 3.5GiB reserve and a further 1GiB cushion. No others' deletion.
used=sum(p.stat().st_size for p in log.rglob('*') if p.is_file())
free=shutil.disk_usage(root).free;forecast=used+240000032
assert forecast<400000000 and free>240000032+int(4.5*1024**3)
(log/'disk-preflight.json').write_text(json.dumps({'free_bytes':free,'owned_current_bytes':used,'owned_forecast_bytes':forecast,'budget_bytes':400000000,'PRNA_reserve_bytes':int(3.5*1024**3),'plan':'one complete240000032-byte actual-fields.bin; all later full builds compare every actual byte, no second capture'},indent=2)+'\n')
run('fullshape-one',[src/'main','10000000','1'],env={'ZEROPOINT_CAPTURE':str(log/'actual-fields.bin')})
run('fullshape-one-math',[log/'accuracy',log/'actual-fields.bin'])
run('san-actual',[log/'san-main','10000000','1'],env=se|{'ZEROPOINT_COMPARE':str(log/'actual-fields.bin')})
print('PASS',len(receipts),'prerequisite gates including fullshape one actual+independent math+SAN; original100 NOT started')

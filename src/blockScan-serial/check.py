"""All prerequisite gates; NEVER launches original2227104/100 or CMake full."""
import pathlib,subprocess,os,sys,json,time,shutil,struct
src=pathlib.Path(__file__).resolve().parent;root=src.parents[1];log=root/'.porting-state/porting_logs/blockScan-serial/recovery';log.mkdir(parents=True,exist_ok=True)
receipts=[]
def run(name,args,expected=0,env=None):
 t=time.time();e=os.environ.copy();e.update(env or {})
 with (log/(name+'.log')).open('wb') as f:r=subprocess.run([str(x) for x in args],cwd=root,env=e,stdout=f,stderr=subprocess.STDOUT)
 (log/(name+'.exit')).write_text(str(r.returncode)+'\n')
 receipts.append(dict(name=name,command=[str(x) for x in args],environment=env or {},exit=r.returncode,expected=expected,elapsed=time.time()-t))
 (log/'gates.json').write_text(json.dumps(receipts,indent=2)+'\n')
 if r.returncode!=expected:raise RuntimeError(name+' unexpected exit '+str(r.returncode))
flags=['g++','-O3','-std=c++17','-Wall','-Wextra','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto','-I',src]
prod=[src/n for n in ['main.cpp','block.cpp','kernel.cpp','alloc.cpp','reference.cpp']]
ac=[src/n for n in ['accuracy.cpp','source_control.cpp','reference.cpp','block.cpp','kernel.cpp']]
run('make-build',['make','-C',src,'-j2'])
run('audit',[sys.executable,src/'audit.py'])
run('accuracy-build',flags+ac+['-o',log/'accuracy'])
run('fixtures',[log/'accuracy'])
for grid,repeat in [(1,1),(3,2),(7,3)]:
 p=log/('bounded-'+str(grid)+'.bin')
 run('bounded-'+str(grid),[src/'main',str(grid),str(repeat)],env={'BLOCKSCAN_CAPTURE':str(p)})
 run('bounded-math-'+str(grid),[log/'accuracy',p])
run('cmake-configure',['cmake','-S',src,'-B',log/'cmake','-DCMAKE_BUILD_TYPE=Release'])
run('cmake-build',['cmake','--build',log/'cmake','--target','main','blockScan-accuracy','-j2'])
run('cmake-bounded',[log/'cmake/main','7','3'],env={'BLOCKSCAN_CAPTURE':str(log/'cmake.bin')})
run('cmake-math',[log/'cmake/blockScan-accuracy',log/'cmake.bin'])
assert (log/'cmake.bin').read_bytes()==(log/'bounded-7.bin').read_bytes()
san=['g++','-O1','-g','-std=c++17','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie','-I',src]
se={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
run('san-build',san+prod+['-o',log/'san-main'])
run('san-bounded',[log/'san-main','3','2'],env=se|{'BLOCKSCAN_CAPTURE':str(log/'san.bin')})
run('san-accuracy-build',san+ac+['-o',log/'san-accuracy'])
run('san-fullfields',[log/'san-accuracy',log/'san.bin'],env=se)
assert (log/'san.bin').read_bytes()==(log/'bounded-3.bin').read_bytes()
for i,args in enumerate([[],['1'],['1','1','x'],['0','1'],['-1','1'],['1','0'],['1','-1'],['x','1'],['1','x'],['','1'],['2147483648','1'],['1','2147483648'],['1x','1'],['2147483647','2147483647']]):run('cli-'+str(i),[src/'main']+args,1)
run('open-guard',[src/'main','1','1'],1,{'BLOCKSCAN_CAPTURE':str(log/'absent/no.bin')})
run('guard-build',flags+prod+[src/'guards.cpp','-Wl,--wrap=_Znam,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-o',log/'guard-main'])
for n in range(1,8):run('alloc-'+str(n),[log/'guard-main','1','1'],1,{'FAIL_ALLOC':str(n)})
for kind in ['WRITE','CLOSE']:run('io-'+kind,[log/'guard-main','1','1'],1,{'FAIL_'+kind:'1','BLOCKSCAN_CAPTURE':str(log/('failed-'+kind+'.bin'))})
data=(log/'bounded-7.bin').read_bytes();assert len(data)==518608
offsets=[i*8 for i in range(8)]+[64+i*8 for i in range(15)]
offsets += [64+120,64+120+4096,64+120+8192,64+120+12288,64+120+12288+4100,64+120+12288+8200,64+120+12288+12300]
for i,offset in enumerate(offsets):
 d=bytearray(data);d[offset]^=1;p=log/('corrupt-'+str(i)+'.bin');p.write_bytes(d)
 run('corrupt-'+str(i),[log/'accuracy',p],1)
for name,d in [('short',data[:-1]),('trailing',data+b'x')]:
 p=log/(name+'.bin');p.write_bytes(d);run(name,[log/'accuracy',p],1)
run('missing-capture',[log/'accuracy',log/'absent/no.bin'],1)
# Bounded performance forecast only, all18shapes/full100warmups still executed.
run('forecast-native',[src/'main','257','1'],env={'BLOCKSCAN_CAPTURE':str(log/'forecast.bin')})
run('forecast-math',[log/'accuracy',log/'forecast.bin'])
elapsed=receipts[-2]['elapsed'];blocks=18*101*257
(log/'runtime-forecast.json').write_text(json.dumps({'diagnostic_argv':[257,1],'actual_blocks':blocks,'elapsed_seconds':elapsed,'naive_original_seconds':elapsed*(8017574400/blocks),'warning':'Estimate only, CPU contention/shape/runtime overhead differ; original work NEVER reduced, timed out, cancelled or replaced'},indent=2)+'\n')
used=sum(p.stat().st_size for parent in [src,log] for p in parent.rglob('*') if p.is_file());free=shutil.disk_usage(root).free
assert used+518608<100000000 and free>int(4.5*1024**3)
(log/'disk-preflight.json').write_text(json.dumps({'owned_total_bytes':used,'forecast_final_bytes':used+518608,'budget_bytes':100000000,'free_bytes':free,'PRNA_exclusive_reserve_bytes':int(3.5*1024**3)},indent=2)+'\n')
print('PASS',len(receipts),'prerequisite gates; all18cases/source/independent integer+stage math/SAN/CMake closed. Original2227104/100 NOT started.')

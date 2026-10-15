#!/usr/bin/env python3
"""Focused gates only: never launches the original 27/100 native recipe."""
import hashlib,json,os,pathlib,re,subprocess,time,shutil
SRC=pathlib.Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/atomicIntrinsics-serial/recovery'
LOG.mkdir(parents=True,exist_ok=True)
FLAGS=['-std=c++17','-O3','-Wall','-Wextra','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto']
receipts=[]
if (LOG/'gates.json').exists():
    archive=LOG/'gate-attempts'/str(time.time_ns())
    archive.mkdir(parents=True)
    for p in list(LOG.glob('*.log'))+list(LOG.glob('*.exit'))+[LOG/'gates.json']:
        shutil.copy2(p,archive/p.name)
def run(name,cmd,expected=0,env=None):
    start=time.time()
    with (LOG/(name+'.log')).open('wb') as f:
        result=subprocess.run([str(c) for c in cmd],cwd=SRC,env={**os.environ,**(env or {})},stdout=f,stderr=subprocess.STDOUT)
    (LOG/(name+'.exit')).write_text(str(result.returncode)+'\n')
    receipts.append(dict(name=name,command=[str(c) for c in cmd],expected_exit=expected,exit=result.returncode,runtime_s=time.time()-start))
    (LOG/'gates.json').write_text(json.dumps(receipts,indent=2)+'\n')
    if result.returncode!=expected:
        raise RuntimeError(f'{name}: exit{result.returncode}, expected{expected}: {LOG/(name+".log")}')
    print(f'{name}: PASS exit{result.returncode}',flush=True)
def audit():
    baseline='7b22e57cd8ca9bcf39180cce3f4b4f086e9b780f'
    tracked=subprocess.check_output(['git','ls-tree','-r','--name-only',baseline,'--','src/atomicIntrinsics-omp','src/atomicIntrinsics-cuda'],cwd=ROOT,text=True).splitlines()
    upstream=[ROOT/p for p in tracked]
    hashes={}
    for p in upstream:
        relative=str(p.relative_to(ROOT))
        original=subprocess.check_output(['git','show',baseline+':'+relative],cwd=ROOT)
        assert p.read_bytes()==original,relative+' upstream changed'
        hashes[relative]=hashlib.sha256(original).hexdigest()
    for family in ['omp','cuda']:
        assert './$(program) 27 100' in (ROOT/f'src/atomicIntrinsics-{family}/Makefile').read_text()
    assert './$(program) 27 100' in (SRC/'Makefile').read_text()
    k=(SRC/'kernels.cpp').read_text()
    assert k.count('template <class T>')==1
    assert 'for (size_t tid = 0; tid < len; ++tid)' in k
    for j in range(9): assert f'data[{j}] =' in k
    assert not re.search(r'#pragma|std::atomic|atomic(Add|Sub|Max|Min|And|Or|Xor|Inc|Dec)\(|__m[0-9]|std::thread|omp_get|std::sort',k)
    main=(SRC/'main.cpp').read_text()
    assert main.count('testKernelSerial(data, len);')==2
    assert 'for (int i = 0; i < repeat; ++i)' in main
    assert 'numThreads = 256' in main
    dis=subprocess.check_output(['objdump','-Cd',str(SRC/'main')],text=True)
    calls=re.findall(r'call.*<void testKernelSerial',dis)
    assert len(calls)>=4, 'separate native kernel calls missing'
    syms=subprocess.check_output(['nm','-C',str(SRC/'kernels.o')],text=True)
    assert 'testKernelSerial<int>' in syms and 'testKernelSerial<unsigned int>' in syms
    (LOG/'source-audit.json').write_text(json.dumps(dict(status='PASS',baseline=baseline,upstream_sha256=hashes,opaque_calls=len(calls),operations=9,types=['int32','uint32'],rng_draws=0,physical_calls=400,logical_visits=53687091200,source_policy='defined uint32 ring, PTX shl32 clamp; signed extrema preserved'),indent=2)+'\n')
if __name__=='__main__':
    run('build',['make','-B','-j2'])
    run('accuracy-build',['g++',*FLAGS,'check/accuracy.cpp','kernels.cpp','-o',LOG/'accuracy'])
    run('fixtures',[LOG/'accuracy'])
    audit()
    run('cmake-configure',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2'])
    for name,exe in [('native',SRC/'main'),('cmake',LOG/'cmake/atomicIntrinsics-serial')]:
        capture=LOG/(name+'-small.bin')
        run(name+'-small',[exe,'8','3'],env={'ATOMIC_CAPTURE':str(capture)})
        run(name+'-actual',[LOG/'accuracy',capture,'8','3'])
        assert (LOG/(name+'-small.log')).read_text().count('PASS\n')==2
    for i,args in enumerate([[],['8'],['8','1','2'],['bad','1'],['7','1'],['32','1'],['-1','1'],['8','0'],['8','-1'],['8','2147483648'],['8x','1'],['8',''],['999999999999999999999','1']]):
        run(f'cli-{i:02}',[SRC/'main',*args],1)
    run('open-failure',[SRC/'main','8','1'],1,{'ATOMIC_CAPTURE':str(LOG/'missing-directory/out.bin')})
    run('fault-build',['g++',*FLAGS,'main.cpp','kernels.cpp','check/faults.cpp','-Wl,--wrap=fwrite,--wrap=fclose','-o',LOG/'fault-main'])
    for mode in ['WRITE','CLOSE']:
        run('fault-'+mode.lower(),[LOG/'fault-main','8','1'],1,{'ATOMIC_CAPTURE':str(LOG/'fault.bin'),'ATOMIC_FAIL_'+mode:'1'})
    original=(LOG/'native-small.bin').read_bytes()
    # Every actual field independently corrupted, plus truncation and trailing byte.
    for i in range(36):
        data=bytearray(original);data[4*i]^=1
        p=LOG/f'corrupt-{i:02}.bin';p.write_bytes(data)
        run(f'corruption-{i:02}',[LOG/'accuracy',p,'8','3'],1)
    for name,data in [('truncated',original[:-1]),('trailing',original+b'x')]:
        p=LOG/(name+'.bin');p.write_bytes(data)
        run(name,[LOG/'accuracy',p,'8','3'],1)
    san=['-std=c++17','-O1','-g','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
    env={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    run('san-build',['g++',*san,'main.cpp','kernels.cpp','-o',LOG/'san-main'])
    run('san-native',[LOG/'san-main','12','3'],env={**env,'ATOMIC_CAPTURE':str(LOG/'san.bin')})
    run('san-fixtures-build',['g++',*san,'check/accuracy.cpp','kernels.cpp','-o',LOG/'san-accuracy'])
    run('san-fixtures',[LOG/'san-accuracy'],env=env)
    run('san-actual',[LOG/'san-accuracy',LOG/'san.bin','12','3'],env=env)
    (LOG/'gates.exit').write_text('0\n')
    print(f'PASS {len(receipts)} gates + source audit',flush=True)

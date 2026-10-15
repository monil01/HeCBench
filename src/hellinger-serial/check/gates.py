#!/usr/bin/env python3
"""Bounded/source/math integration only. Never launch original100 or full1."""
import hashlib,json,os,pathlib,re,shutil,subprocess,time
SRC=pathlib.Path(__file__).resolve().parents[1];ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/hellinger-serial/recovery';LOG.mkdir(parents=True,exist_ok=True)
BASE='e14a0f9ff624c85d5469fef00ffabf57d2764cd7'
FLAGS=['-O3','-std=c++17','-Wall','-Wextra','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto']
rows=[]
def run(name,cmd,expected=0,env=None):
    if (LOG/(name+'.log')).exists():
        archive=LOG/'attempts'/str(time.time_ns());archive.mkdir(parents=True)
        for ext in ['.log','.exit']:
            p=LOG/(name+ext)
            if p.exists():shutil.copy2(p,archive/p.name)
    start=time.time()
    with (LOG/(name+'.log')).open('wb') as f:
        p=subprocess.run([str(c) for c in cmd],cwd=SRC,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,**(env or {})})
    (LOG/(name+'.exit')).write_text(str(p.returncode)+'\n')
    rows.append(dict(name=name,command=[str(c) for c in cmd],exit=p.returncode,expected=expected,runtime_s=time.time()-start))
    (LOG/'gates.json').write_text(json.dumps(rows,indent=2)+'\n')
    if p.returncode!=expected:raise RuntimeError(f'{name}: actual{p.returncode} expected{expected}; {LOG/(name+".log")}')
    print(name+': PASS exit'+str(p.returncode),flush=True)
def audit():
    paths=subprocess.check_output(['git','ls-tree','-r','--name-only',BASE,'--','src/hellinger-omp','src/hellinger-cuda'],cwd=ROOT,text=True).splitlines()
    upstream={}
    for name in paths:
        original=subprocess.check_output(['git','show',BASE+':'+name],cwd=ROOT)
        assert (ROOT/name).read_bytes()==original,name
        upstream[name]=hashlib.sha256(original).hexdigest()
    assert (SRC/'verify.h').read_bytes()==(ROOT/'src/hellinger-cuda/verify.h').read_bytes()
    assert '../hellinger' not in (SRC/'Makefile').read_text()
    for family in ['serial','omp','cuda']:assert './$(program) 100' in (ROOT/f'src/hellinger-{family}/Makefile').read_text()
    k=(SRC/'kernels.cpp').read_text()
    for text in ['for(int i=0;i<m;++i)','for(int j=0;j<p;++j)','for(int k=0;k<n;++k)','SQRT(a[i*n+k]*b[k*p+j])','(!std::signbit(value))','SQRT(gate*value)']:assert text in k,text
    assert not re.search(r'columns|sink|template\s*<|#pragma|std::thread|std::atomic|__m128|__m256|__m512',k)
    main=(SRC/'main.cpp').read_text();assert 'r<repeat' in main and main.count('new(std::nothrow)')==4
    assert 'std::srand(123)' in main and 'std::rand()%256' in main
    for binary in ['main','main-fp64']:
        dis=subprocess.check_output(['objdump','-Cd',str(SRC/binary)],text=True)
        (LOG/(binary+'-disassembly.txt')).write_text(dis)
        assert re.search(r'call.*<hellinger\(',dis),'opaque kernel call missing'
    receipt=dict(status='PASS',baseline=BASE,upstream_sha256=upstream,owned_verify_byte_identical=True,
      m=768,n=1536,p=3072,repeat=100,terms_per_call=3623878656,terms_per_precision_standard=362387865600,
      source_authority='OMP full i-j-k; literal VerifyResult i-k-j strict abs1e-5',
      source_GPU_limit='FP64 CUDA copies sizeof(int), not sizeof(double); no device parity claim',
      RNG='srand123,4718592raw rand()%256 in row-major b,source FP column sum/division',
      capture_forecast_both_diagnostics_and_standards=254803968,owned_budget=500000000,
      independent='LD actual normalized affinity and sqrt-vector distance; ideal integer probabilities; uniform-a reuse ONLY after every actual a checked')
    (LOG/'source-audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':
    for precision,fp64 in [('fp32','no'),('fp64','yes')]:
        defs=['-DDOUBLE_PRECISION'] if fp64=='yes' else []
        binary=SRC/('main-fp64' if fp64=='yes' else 'main')
        run('build-'+precision,['make','-B','-j2','FP64='+fp64,'VERIFY=yes'])
        run('build-noverify-'+precision,['make','-B','-j2','FP64='+fp64,'VERIFY=no'])
        run('accuracy-build-'+precision,['g++',*FLAGS,*defs,'check/accuracy.cpp','kernels.cpp','-o',LOG/('accuracy-'+precision)])
        run('fixtures-'+precision,[LOG/('accuracy-'+precision)])
        run('driver-build-'+precision,['g++',*FLAGS,*defs,'check/driver.cpp','kernels.cpp','-o',LOG/('driver-'+precision)])
        cap=LOG/('small-'+precision);cap.mkdir(exist_ok=True)
        run('small-'+precision,[LOG/('driver-'+precision),'3','17','13'],env={'HELLINGER_CAPTURE_DIR':str(cap)})
        run('small-actual-'+precision,[LOG/('accuracy-'+precision),cap,'3','17','13'])
        run('noverify-probe-build-'+precision,['g++',*FLAGS,*defs,'check/noverify.cpp','verification.cpp','-o',LOG/('noverify-'+precision)])
        run('noverify-probe-'+precision,[LOG/('noverify-'+precision)])
        for verify in ['ON','OFF']:
            build=LOG/('cmake-'+precision+'-'+verify)
            run('cmake-configure-'+precision+'-'+verify,['cmake','-S',SRC,'-B',build,'-DCMAKE_BUILD_TYPE=Release','-DFP64='+('ON' if fp64=='yes' else 'OFF'),'-DVERIFY='+verify])
            run('cmake-build-'+precision+'-'+verify,['cmake','--build',build,'-j2'])
            run('cmake-cli-'+precision+'-'+verify,[build/'hellinger-serial','0'],1)
        for j,args in enumerate([[],['0'],['-1'],['abc'],['1x'],[''],['2147483648'],['1','2']]):run(f'cli-{precision}-{j}',[binary,*args],1)
        run('fault-build-'+precision,['g++',*FLAGS,*defs,'-DVERIFY','main.cpp','kernels.cpp','verification.cpp','check/faults.cpp','-Wl,--wrap=fwrite,--wrap=fclose','-o',LOG/('fault-'+precision)])
        for number in range(1,5):run('alloc-'+precision+'-'+str(number),[LOG/('fault-'+precision),'1'],1,{'HELLINGER_FAIL_ALLOC':str(number)})
        run('fault-driver-build-'+precision,['g++',*FLAGS,*defs,'check/driver.cpp','kernels.cpp','check/faults.cpp','-Wl,--wrap=fwrite,--wrap=fclose','-o',LOG/('fault-driver-'+precision)])
        run('open-'+precision,[LOG/('driver-'+precision),'3','17','13'],1,{'HELLINGER_CAPTURE_DIR':str(LOG/'missing-dir')})
        for fault in ['WRITE','CLOSE']:run(fault.lower()+'-'+precision,[LOG/('fault-driver-'+precision),'3','17','13'],1,{'HELLINGER_CAPTURE_DIR':str(LOG),'HELLINGER_FAIL_'+fault:'1'})
        corrupt=LOG/('corrupt-'+precision);corrupt.mkdir(exist_ok=True)
        for source in cap.iterdir():shutil.copy2(source,corrupt/source.name)
        for name in ['a.bin','b.bin','c_host.bin','c_back.bin']:
            original=(cap/name).read_bytes();changed=bytearray(original);changed[0]^=128
            (corrupt/name).write_bytes(changed)
            # A small mantissa change can remain mathematically/source within
            # tolerance for outputs, so corruption guard uses truncation there.
            if name in ['c_host.bin','c_back.bin']:(corrupt/name).write_bytes(original[:-1])
            run('corrupt-'+precision+'-'+name,[LOG/('accuracy-'+precision),corrupt,'3','17','13'],1)
            (corrupt/name).write_bytes(original)
        san=['-std=c++17','-O1','-g','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
        env={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
        run('san-build-'+precision,['g++',*san,*defs,'check/accuracy.cpp','kernels.cpp','-o',LOG/('san-accuracy-'+precision)])
        run('san-fixtures-'+precision,[LOG/('san-accuracy-'+precision)],env=env)
        run('san-driver-build-'+precision,['g++',*san,*defs,'check/driver.cpp','kernels.cpp','-o',LOG/('san-driver-'+precision)])
        san_cap=LOG/('san-small-'+precision);san_cap.mkdir(exist_ok=True)
        run('san-native-'+precision,[LOG/('san-driver-'+precision),'3','17','13'],env={**env,'HELLINGER_CAPTURE_DIR':str(san_cap)})
        run('san-actual-'+precision,[LOG/('san-accuracy-'+precision),san_cap,'3','17','13'],env=env)
    audit();(LOG/'gates.exit').write_text('0\n');print(f'PASS {len(rows)} gates + source audit',flush=True)

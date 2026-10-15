#!/usr/bin/env python3
"""Focused gates: never runs original full native. All artifacts stay private."""
import hashlib,json,os,pathlib,re,shutil,subprocess,time
SRC=pathlib.Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/atomicCost-serial/recovery'
LOG.mkdir(parents=True,exist_ok=True)
BASE='12f308c775fcbce71701760b69fe11a5f480cde9'
FLAGS=['-std=c++17','-O3','-Wall','-Wextra','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto']
receipts=[]
def run(name,cmd,expected=0,env=None):
    if (LOG/(name+'.log')).exists():
        archive=LOG/'attempts'/str(time.time_ns());archive.mkdir(parents=True)
        for ending in ['.log','.exit']:
            p=LOG/(name+ending)
            if p.exists():shutil.copy2(p,archive/p.name)
    start=time.time()
    with (LOG/(name+'.log')).open('wb') as f:
        p=subprocess.run([str(c) for c in cmd],cwd=SRC,env={**os.environ,**(env or {})},stdout=f,stderr=subprocess.STDOUT)
    (LOG/(name+'.exit')).write_text(str(p.returncode)+'\n')
    receipts.append(dict(name=name,command=[str(c) for c in cmd],expected_exit=expected,exit=p.returncode,runtime_s=time.time()-start))
    (LOG/'gates.json').write_text(json.dumps(receipts,indent=2)+'\n')
    if p.returncode!=expected:raise RuntimeError(f'{name}: actual{p.returncode} expected{expected}; {LOG/(name+".log")}')
    print(f'{name}: PASS exit{p.returncode}',flush=True)
def source_cpu():
    omp=(ROOT/'src/atomicCost-omp/main.cpp').read_text()
    start=omp.index('// measure cost of additions without atomics')
    end=omp.index('template <typename T>\nvoid atomicCost')
    body='\n'.join(line for line in omp[start:end].splitlines() if not line.lstrip().startswith('#pragma'))
    body=body.replace('woAtomicOnGlobalMem','sourceWo').replace('wiAtomicOnGlobalMem','sourceWi')
    wrappers='\n'
    for ty,label in [('double','Double'),('int','Int'),('float','Float')]:
        wrappers+=f'void source{label}({ty}* p,int size,int n,int repeat,bool wi) {{\n for(int r=0;r<repeat;++r) {{ if(wi) sourceWi(p,size,n); else sourceWo(p,size,n); }}\n}}\n'
    (LOG/'source_cpu.cpp').write_text('// Generated from exact original OMP loop bodies, stripped pragmas only.\n'+body+wrappers)
    return body
def audit(body):
    tracked=subprocess.check_output(['git','ls-tree','-r','--name-only',BASE,'--','src/atomicCost-omp','src/atomicCost-cuda'],cwd=ROOT,text=True).splitlines()
    upstream={}
    for name in tracked:
        old=subprocess.check_output(['git','show',BASE+':'+name],cwd=ROOT)
        assert (ROOT/name).read_bytes()==old,name+' upstream modified'
        upstream[name]=hashlib.sha256(old).hexdigest()
    def normalize(s):return re.sub(r'\s+','',s)
    actual=(SRC/'kernels.cpp').read_text()
    for name in ['woAtomicOnGlobalMem','wiAtomicOnGlobalMem']:
        original=body.replace('sourceWo','woAtomicOnGlobalMem').replace('sourceWi','wiAtomicOnGlobalMem')
        pattern=r'template <typename T>\s+void '+name+r'\(.*?\n\}'
        before=re.search(pattern,original,re.S).group()
        after=re.search(pattern,actual,re.S).group()
        # Only signedness-warning cast added to outer bound; n is positive.
        assert normalize(before)==normalize(after.replace('(unsigned int)n','n')),name+' body mismatch'
    assert not re.search(r'#pragma|std::atomic|omp_get|__m128|__m256|__m512|std::thread',actual)
    assert actual.count('template <typename T>')==2
    for family in ['serial','omp','cuda']:
        make=(ROOT/f'src/atomicCost-{family}/Makefile').read_text()
        assert './$(program) 1 10' in make and './$(program) 16 10' in make
    main=(SRC/'main.cpp').read_text()
    assert 'const int length = 922521600;' in main
    assert 'checksum' not in main and 'samples' not in main
    assert 'std::memcmp(result_wi,result_wo,bytes)' in main
    assert 'for(int i=0;i<repeat;++i) wiAtomicOnGlobalMem' in main
    assert 'for(int i=0;i<repeat;++i) woAtomicOnGlobalMem' in main
    dis=subprocess.check_output(['objdump','-Cd',str(SRC/'main')],text=True)
    (LOG/'main-disassembly.txt').write_text(dis)
    calls=re.findall(r'call.*<void (?:wi|wo)AtomicOnGlobalMem',dis)
    assert len(calls)>=6, 'opaque native repeat calls missing'
    syms=subprocess.check_output(['nm','-C',str(SRC/'kernels.o')],text=True)
    for ty in ['double','int','float']:
        for name in ['wi','wo']:assert name+'AtomicOnGlobalMem<'+ty+'>' in syms
    receipt=dict(status='PASS',baseline=BASE,upstream_sha256=upstream,
      literal_source_cpu_sha256=hashlib.sha256((LOG/'source_cpu.cpp').read_bytes()).hexdigest(),
      source_transform='strip omp pragmas; rename two function symbols; per-type repeat wrappers',
      production_transform='same bodies; remove pragmas; explicit unsigned outer bound; scalar atomic update',
      opaque_call_sites=len(calls),shapes=[[1,10],[16,10]],length=922521600,
      numeric_families=['binary64','int32','binary32'],physical_calls=120,inner_additions=110702592000,
      raw_all_output_bytes=31365734400,lossless_encoding='adjacent actual pair RLE; every byte scanned',
      source_policy='CUDA explicit zeros; OMP alloc mapping does not publish host memset; no standard precision drift')
    (LOG/'source-audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':
    body=source_cpu()
    run('build',['make','-B','-j2'])
    run('accuracy-build',['g++',*FLAGS,'check/accuracy.cpp','kernels.cpp',LOG/'source_cpu.cpp','-o',LOG/'accuracy'])
    run('fixtures',[LOG/'accuracy'])
    audit(body)
    run('driver-build',['g++',*FLAGS,'check/driver.cpp','kernels.cpp','-o',LOG/'driver'])
    small=LOG/'small';small.mkdir(exist_ok=True)
    for size in [1,16]:
        run('small-'+str(size),[LOG/'driver','4096',str(size),'10'],env={'ATOMIC_COST_CAPTURE_DIR':str(small)})
        for family in [1,2,3]:run(f'actual-{size}-{family}',[LOG/'accuracy',small/f'shape-{size}-family-{family}.rle','4096',str(size),'10',str(family)])
    run('cmake-configure',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2'])
    run('cmake-cli',[LOG/'cmake/atomicCost-serial','0','10'],1)
    for i,args in enumerate([[],['1'],['1','10','extra'],['bad','1'],['0','1'],['-1','1'],['17','1'],['1','1e2'],['1','0'],['16','-1'],['1','2147483648'],['1x','1'],['','1'],['1','']]):
        run(f'cli-{i:02}',[SRC/'main',*args],1)
    for i,args in enumerate([['0','1','1'],['4096','0','1'],['4097','16','1'],['4096','3','1'],['512','16','1'],['4096','1','0']]):
        run(f'driver-guard-{i}',[LOG/'driver',*args],1)
    run('open-failure',[LOG/'driver','4096','1','1'],1,{'ATOMIC_COST_CAPTURE_DIR':str(LOG/'missing-dir')})
    run('fault-build',['g++',*FLAGS,'check/driver.cpp','kernels.cpp','check/faults.cpp','-Wl,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-o',LOG/'fault-driver'])
    for i in [1,2]:run('alloc-failure-'+str(i),[LOG/'fault-driver','4096','1','1'],1,{'ATOMIC_FAIL_ALLOC':str(i)})
    for mode in ['WRITE','CLOSE']:run('io-failure-'+mode.lower(),[LOG/'fault-driver','4096','1','1'],1,{'ATOMIC_COST_CAPTURE_DIR':str(LOG),'ATOMIC_FAIL_'+mode:'1'})
    original=(small/'shape-1-family-1.rle').read_bytes()
    # Every header/run/pair field separately corrupted, plus truncation/trailing.
    mutations=[('magic',0),('width',8),('size',12),('repeat',16),('family',20),('length',24),('run1',32),('wi-first',40),('wi-second',48),('wi-end',56),('run2',64),('wo-first',72),('wo-second',80),('wo-end',88)]
    for label,offset in mutations:
        data=bytearray(original);data[offset]^=1
        p=LOG/('corrupt-'+label+'.rle');p.write_bytes(data)
        run('corrupt-'+label,[LOG/'accuracy',p,'4096','1','10','1'],1)
    for label,data in [('truncated',original[:-1]),('trailing',original+b'x')]:
        p=LOG/(label+'.rle');p.write_bytes(data)
        run(label,[LOG/'accuracy',p,'4096','1','10','1'],1)
    san=['-std=c++17','-O1','-g','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
    env={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    run('san-driver-build',['g++',*san,'check/driver.cpp','kernels.cpp','-o',LOG/'san-driver'])
    run('san-fixtures-build',['g++',*san,'check/accuracy.cpp','kernels.cpp',LOG/'source_cpu.cpp','-o',LOG/'san-accuracy'])
    run('san-fixtures',[LOG/'san-accuracy'],env=env)
    san_dir=LOG/'san';san_dir.mkdir(exist_ok=True)
    for size in [1,16]:
        run('san-native-'+str(size),[LOG/'san-driver','4096',str(size),'10'],env={**env,'ATOMIC_COST_CAPTURE_DIR':str(san_dir)})
        for family in [1,2,3]:run(f'san-actual-{size}-{family}',[LOG/'san-accuracy',san_dir/f'shape-{size}-family-{family}.rle','4096',str(size),'10',str(family)],env=env)
    (LOG/'gates.exit').write_text('0\n')
    print(f'PASS {len(receipts)} gates + literal source audit',flush=True)

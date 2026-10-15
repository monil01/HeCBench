#!/usr/bin/env python3
import hashlib,json,os,pathlib,re,shutil,subprocess,time
SRC=pathlib.Path(__file__).resolve().parents[1];ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/channelSum-serial/recovery'
LOG.mkdir(parents=True,exist_ok=True)
BASE='552d6d7ac5ad395aa94e1790d75a27e80d9901e1'
FLAGS=['-std=c++17','-O3','-Wall','-Wextra','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto']
receipts=[]
def run(name,cmd,expected=0,env=None):
    if (LOG/(name+'.log')).exists():
        d=LOG/'attempts'/str(time.time_ns());d.mkdir(parents=True)
        for ext in ['.log','.exit']:
            p=LOG/(name+ext)
            if p.exists():shutil.copy2(p,d/p.name)
    begin=time.time()
    with (LOG/(name+'.log')).open('wb') as f:
        job=subprocess.run([str(c) for c in cmd],cwd=SRC,env={**os.environ,**(env or {})},stdout=f,stderr=subprocess.STDOUT)
    (LOG/(name+'.exit')).write_text(str(job.returncode)+'\n')
    receipts.append(dict(name=name,command=[str(c) for c in cmd],expected_exit=expected,exit=job.returncode,runtime_s=time.time()-begin))
    (LOG/'gates.json').write_text(json.dumps(receipts,indent=2)+'\n')
    if job.returncode!=expected:raise RuntimeError(f'{name}: actual{job.returncode} expected{expected} {LOG/(name+".log")}')
    print(f'{name}: PASS exit{job.returncode}',flush=True)
def audit():
    paths=subprocess.check_output(['git','ls-tree','-r','--name-only',BASE,'--','src/channelSum-omp','src/channelSum-cuda'],text=True,cwd=ROOT).splitlines()
    upstream={}
    for name in paths:
        baseline=subprocess.check_output(['git','show',BASE+':'+name],cwd=ROOT)
        assert (ROOT/name).read_bytes()==baseline,name
        upstream[name]=hashlib.sha256(baseline).hexdigest()
    for family in ['serial','omp','cuda']:assert '224 224 100' in (ROOT/f'src/channelSum-{family}/Makefile').read_text()
    main=(SRC/'main.cpp').read_text();kernels=(SRC/'kernels.cpp').read_text()
    assert 'n <= 64; n *= 4' in main and 'c <= 512; c *= 4' in main
    assert main.count('i < repeat; i++')==2
    assert 'std::srand(numel)' in main and 'std::rand() % 256' in main
    assert main.index('"nhwc",sum,sumsq')<main.index('ref_nhwc(n, c')
    assert main.index('"nchw",sum,sumsq')<main.index('ref_nchw(n, c')
    assert not re.search(r'template\s*<|#pragma|omp_get|std::atomic|std::thread|__m128|__m256|__m512',kernels)
    for expression in ['(batch*c_count+c)*hxw+hw','i*c_count+c','m_val+=value;v_val+=value*value;']:
        assert expression in kernels
    dis=subprocess.check_output(['objdump','-Cd',str(SRC/'main')],text=True)
    (LOG/'main-disassembly.txt').write_text(dis)
    assert len(re.findall(r'call.*<channel_sum_n(?:hwc|chw)\(',dis))>=2,'opaque physical calls missing'
    receipt=dict(status='PASS',baseline=BASE,upstream_sha256=upstream,
      source_reference='OMP channel-outer reduction loop domains/indexes; CUDA collective coverage equivalent in selected modulo32 ring',
      cuda_nhwc='C blocks,256lanes; i=lane+k*256 partitions N*HxW',
      cuda_nchw='C blocks; block(x,y)=(1,128)/(2,64)/(4,32)/(8,16); n=x+k*dimX,hw=y+j*dimY partitions all N*HxW; only lane0 publishes',
      collective_policy='scalar OMP preferred; ring addition associative/commutative, all terms and channels retained; no literal undefined-signed CUDA compiler parity asserted',
      shapes=12,layouts=2,physical_calls=2400,input_elements=2866053120,logical_input_visits=573210624000,
      captured_output_words=10752,input_encoding='lossless values0..255 in one byte, all words checked before encoding',RNG='srand(numel), exactly numel rand()%256 draws per shape')
    (LOG/'source-audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':
    run('build',['make','-B','-j2'])
    run('accuracy-build',['g++',*FLAGS,'check/accuracy.cpp','kernels.cpp','reference.cpp','-o',LOG/'accuracy'])
    run('fixtures',[LOG/'accuracy']);audit()
    small=LOG/'small';small.mkdir(exist_ok=True)
    run('small-native',[SRC/'main','7','5','3'],env={'CHANNEL_SUM_CAPTURE_DIR':str(small)})
    run('small-actual',[LOG/'accuracy',small,'7','5','3'])
    assert (LOG/'small-native.log').read_text().count('Verification PASS')==24
    run('cmake-configure',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2'])
    cm=LOG/'cmake-small';cm.mkdir(exist_ok=True)
    run('cmake-native',[LOG/'cmake/main','3','2','2'],env={'CHANNEL_SUM_CAPTURE_DIR':str(cm)})
    run('cmake-actual',[LOG/'accuracy',cm,'3','2','2'])
    for i,args in enumerate([[],['1'],['1','1'],['1','1','1','extra'],['0','1','1'],['1','-1','1'],['1','1','0'],['abc','1','1'],['1','1','1x'],['256','256','1'],['2147483648','1','1'],['','1','1'],['1','1','99999999999999999999999']]):
        run(f'cli-{i:02}',[SRC/'main',*args],1)
    run('fault-build',['g++',*FLAGS,'main.cpp','kernels.cpp','reference.cpp','check/faults.cpp','-Wl,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-o',LOG/'fault-main'])
    for i in range(1,5):run('alloc-failure-'+str(i),[LOG/'fault-main','1','1','1'],2,{'CHANNEL_FAIL_ALLOC':str(i)})
    run('open-failure',[SRC/'main','1','1','1'],1,{'CHANNEL_SUM_CAPTURE_DIR':str(LOG/'missing-dir')})
    for mode in ['WRITE','CLOSE']:run('io-failure-'+mode.lower(),[LOG/'fault-main','1','1','1'],1,{'CHANNEL_SUM_CAPTURE_DIR':str(LOG),'CHANNEL_FAIL_'+mode:'1'})
    # Work in a small hardlinked copy: replace each mutation file before writing
    # so no shared inode (and no original evidence) is altered.
    corrupt=LOG/'corrupt';corrupt.mkdir(exist_ok=True)
    for p in small.iterdir():
        dst=corrupt/p.name
        if not dst.exists():os.link(p,dst)
    def mutate(label,name,data):
        target=corrupt/name
        if target.exists():target.unlink()
        target.write_bytes(data)
        run('corrupt-'+label,[LOG/'accuracy',corrupt,'7','5','3'],1)
        target.unlink();os.link(small/name,target)
    original=(small/'N1-C32.input').read_bytes()
    for label,offset in [('inputmagic',0),('inputshape',4),('inputbytes',28),('inputlast',len(original)-1)]:
        data=bytearray(original);data[offset]^=1;mutate(label,'N1-C32.input',data)
    for layout in ['nhwc','nchw']:
        name='N1-C32.'+layout;original=(small/name).read_bytes()
        for label,offset in [('header',0),('sumfirst',24),('sumlast',24+31*4),('sqfirst',24+32*4),('sqlast',len(original)-4)]:
            data=bytearray(original);data[offset]^=1;mutate(layout+'-'+label,name,data)
        mutate(layout+'-truncated',name,original[:-1]);mutate(layout+'-trailing',name,original+b'x')
    san=['-std=c++17','-O1','-g','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
    env={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    run('san-build',['g++',*san,'main.cpp','kernels.cpp','reference.cpp','-o',LOG/'san-main'])
    run('san-fixtures-build',['g++',*san,'check/accuracy.cpp','kernels.cpp','reference.cpp','-o',LOG/'san-accuracy'])
    run('san-fixtures',[LOG/'san-accuracy'],env=env)
    sd=LOG/'san-small';sd.mkdir(exist_ok=True)
    run('san-native',[LOG/'san-main','3','2','2'],env={**env,'CHANNEL_SUM_CAPTURE_DIR':str(sd)})
    run('san-actual',[LOG/'san-accuracy',sd,'3','2','2'],env=env)
    (LOG/'gates.exit').write_text('0\n');print(f'PASS {len(receipts)} gates + source audit',flush=True)

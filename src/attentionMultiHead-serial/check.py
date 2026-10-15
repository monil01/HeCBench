#!/usr/bin/env python3
"""Owned foreground lifecycle; source/frozen proof, then original full work once."""
import pathlib,subprocess,os,json,time,hashlib,re,struct
ROOT=pathlib.Path(__file__).resolve().parents[2];SRC=ROOT/'src/attentionMultiHead-serial'
LOG=ROOT/'.porting-state/porting_logs/attentionMultiHead-serial'
LOG.mkdir(parents=True,exist_ok=True)
receipts=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(name,cmd,expected=0,cwd=ROOT,env=None):
    e=os.environ.copy();e.update(env or {});start=time.time()
    with (LOG/(name+'.log')).open('wb') as out:
        p=subprocess.Popen([str(x) for x in cmd],cwd=cwd,env=e,stdout=out,stderr=subprocess.STDOUT)
        (LOG/(name+'.process.json')).write_text(json.dumps(dict(pid=p.pid,parent=os.getpid(),cmd=[str(x) for x in cmd],cwd=str(cwd),start=start,env=env or {}),indent=2))
        rc=p.wait()
    (LOG/(name+'.exit')).write_text(str(rc)+'\n')
    receipts.append(dict(name=name,exit=rc,expected=expected,elapsed=time.time()-start))
    (LOG/'gates.json').write_text(json.dumps(receipts,indent=2))
    if rc!=expected:raise RuntimeError(name+' actual '+str(rc)+' expected '+str(expected))
def normalized(s):
    s=re.sub(r'//[^\n]*','',s);s=re.sub(r'/\*[\s\S]*?\*/','',s);s=re.sub(r'\s+','',s);return s
def main():
    with (LOG/'lifecycle.started').open('x') as f:f.write(str(os.getpid())+'\n')
    omp=(ROOT/'src/attentionMultiHead-omp/main.cpp').read_text()
    original='void mha_serial'+omp.split('void mha_omp',1)[1].split('\nint main',1)[0]
    original=re.sub(r'^\s*#pragma omp.*$','',original,flags=re.M).replace('float dp[n_steps];','float dp[512];')
    own=(SRC/'kernels.cpp').read_text().split('void mha_serial',1)[1]
    own='void mha_serial'+own.replace('  ++production_calls;\n','').replace('  (void)block_size;\n','')
    assert normalized(original)==normalized(own),'production source body drift'
    ref=(ROOT/'src/attentionMultiHead-cuda/reference.h').read_text()
    ref=re.sub(r'^\s*#pragma omp.*$','',ref,flags=re.M).replace('float buffer[qk_col / nhead + n_steps];','float buffer[512];').replace('float dp[n_steps];','float dp[512];')
    own=(SRC/'source_cpu.cpp').read_text().split('void mha_reference',1)[1]
    assert normalized(ref)==normalized('void mha_reference'+own),'source reference body drift'
    upstream={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/attentionMultiHead-omp/main.cpp',ROOT/'src/attentionMultiHead-omp/Makefile',ROOT/'src/attentionMultiHead-cuda/main.cu',ROOT/'src/attentionMultiHead-cuda/reference.h']}
    (LOG/'source-audit.json').write_text(json.dumps(dict(status='PASS',production_tokens_exact_except=['name','count','fixeddp512'],source_reference_tokens_exact_except=['pragmas','fixedarrays512'],upstream=upstream),indent=2))
    disk=os.statvfs(ROOT);free=disk.f_bavail*disk.f_frsize
    assert free>3758096384+4000000000+100000000,'disk reserve'
    (LOG/'disk-preflight.json').write_text(json.dumps(dict(free=free,prna=3758096384,others=4000000000,own=100000000)))
    run('build',['make','-C',SRC,'-j2'])
    run('fixtures',[SRC/'accuracy'])
    run('bounded',[SRC/'main','3','2','3','7','9'],env={'MHA_CAPTURE':str(LOG/'bounded.bin')})
    run('bounded-actual',[SRC/'accuracy',LOG/'bounded.bin'])
    run('cmake-config',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2'])
    run('cmake-fixtures',[LOG/'cmake/attentionMultiHead-accuracy'])
    run('parent-config',['cmake','-S',LOG/'parent-project','-B',LOG/'parent-build','-DCMAKE_BUILD_TYPE=Release'])
    run('parent-build',['cmake','--build',LOG/'parent-build','-j2'])
    run('parent-fixtures',[LOG/'parent-build/a/attentionMultiHead-accuracy'])
    flags=['g++','-O1','-g','-std=c++17','-ffp-contract=off','-fno-lto','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
    for name,source in [('san-native','main.cpp'),('san-accuracy','accuracy.cpp')]:
        run(name+'-build',flags+[SRC/source,SRC/'kernels.cpp',SRC/'source_cpu.cpp','-o',LOG/name])
    se={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    run('san-fixtures',[LOG/'san-accuracy'],env=se)
    run('san-bounded',[LOG/'san-native','3','2','3','7','9'],env=dict(se,MHA_CAPTURE=str(LOG/'san-bounded.bin')))
    run('san-bounded-actual',[LOG/'san-accuracy',LOG/'san-bounded.bin'],env=se)
    bad=[[],['0'],['-1'],['abc'],['1.2'],['1x'],[''],['2147483648'],['99999999999999999999999'],['1','2'],['1','1','1','0','9'],['1','1','1','512','1'],['1','1','1','256','257'],['1','2147483647','2147483647','511','1'],['1','2147483647','1','1','2']]
    for mode,program in [('host',SRC/'main'),('san',LOG/'san-native')]:
        for i,args in enumerate(bad):run(mode+'-cli-'+str(i),[program]+args,1,env=se if mode=='san' else None)
    for mode,args in [('minimal',['1','1','1','1','1']),('boundary',['1','1','1','511','1'])]:
        run(mode,[SRC/'main']+args,env={'MHA_CAPTURE':str(LOG/(mode+'.bin'))})
        run(mode+'-actual',[SRC/'accuracy',LOG/(mode+'.bin')])
    run('capture-existing',[SRC/'main','1','1','1','1','1'],2,env={'MHA_CAPTURE':str(LOG/'bounded.bin')})
    run('capture-missing',[SRC/'main','1','1','1','1','1'],2,env={'MHA_CAPTURE':str(LOG/'missing/file')})
    run('capture-budget',[SRC/'main','1','1024','16','256','9'],2,env={'MHA_CAPTURE':str(LOG/'never.bin')})
    assert not (LOG/'never.bin').exists()
    run('fault-build',['g++','-O1','-std=c++17','-ffp-contract=off',SRC/'main.cpp',SRC/'kernels.cpp',SRC/'source_cpu.cpp',SRC/'faults.cpp','-Wl,--wrap=malloc','-o',LOG/'fault-native'])
    for i in range(1,6):run('malloc-'+str(i),[LOG/'fault-native','1','1','1','1','1'],2,env={'MHA_FAIL_ALLOC':str(i)})
    raw=(LOG/'bounded.bin').read_bytes();qn=42;kn=378;out=32+(qn+2*kn)*4
    mutations={'short':raw[:-1],'trailing':raw+b'X','repeat':b'\0'*4+raw[4:],
      'calls':raw[:24]+struct.pack('Q',99)+raw[32:],
      'overflow':raw[:4]+struct.pack('ii',2147483647,2147483647)+raw[12:],
      'input':raw[:32]+struct.pack('I',0x7fc00000)+raw[36:],
      'output':raw[:out]+struct.pack('I',0x7fc00000)+raw[out+4:],
      'reference':raw[:out+qn*4]+struct.pack('f',99)+raw[out+qn*4+4:]}
    for name,data in mutations.items():
        p=LOG/('corrupt-'+name+'.bin');p.write_bytes(data)
        for mode,program in [('host',SRC/'accuracy'),('san',LOG/'san-accuracy')]:run(mode+'-reject-'+name,[program,p],2,env=se if mode=='san' else None)
    # Fullshape ONE diagnostic must pass before original100000 native jobs.
    run('diagnostic',[SRC/'main','1'],env={'MHA_CAPTURE':str(LOG/'diagnostic.bin')})
    run('diagnostic-actual',[SRC/'accuracy',LOG/'diagnostic.bin'])
    paths=[p for p in SRC.iterdir() if p.is_file() and (p.suffix in ['.cpp','.h','.py','.md','.o'] or p.name in ['Makefile','CMakeLists.txt','LICENSE','.gitignore','main','accuracy'])]
    paths += [ROOT/p for p in upstream]+[LOG/'cmake/attentionMultiHead-serial',LOG/'cmake/attentionMultiHead-accuracy',LOG/'san-native',LOG/'san-accuracy']
    frozen={str(p.relative_to(ROOT)):sha(p) for p in paths};(LOG/'frozen.json').write_text(json.dumps(frozen,indent=2))
    for mode,cmd,oracle in [('make',['make','run'],SRC/'accuracy'),('cmake',[LOG/'cmake/attentionMultiHead-serial','100000'],LOG/'cmake/attentionMultiHead-accuracy')]:
        capture=LOG/(mode+'-full.bin')
        run(mode+'-full',cmd,cwd=SRC,env={'MHA_CAPTURE':str(capture)})
        text=(LOG/(mode+'-full.log')).read_text();assert text.count('PASS\n')==1 and 'FAIL' not in text
        run(mode+'-actual',[oracle,capture])
        run('san-'+mode+'-actual',[LOG/'san-accuracy',capture],env=se)
        if mode=='cmake':assert capture.read_bytes()==(LOG/'make-full.bin').read_bytes()
        assert capture.stat().st_size==1376288
        assert all(sha(ROOT/p)==v for p,v in frozen.items()),'frozen source/binary changed'
    (LOG/'capture-sha256.json').write_text(json.dumps({p.name:sha(p) for p in LOG.glob('*-full.bin')},indent=2))
    (LOG/'freeze.exit').write_text('0\n');(LOG/'validation.exit').write_text('0\n');(LOG/'lifecycle.exit').write_text('0\n')
    print('PASS original100000 BOTH Make+CMake allcalls, allactual sourceCPU/independentLD/RNG/SANartifact/freeze')
try:main()
except Exception as e:
    (LOG/'lifecycle.exit').write_text('1\n');print('FAIL',repr(e));raise

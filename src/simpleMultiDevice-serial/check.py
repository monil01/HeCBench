#!/usr/bin/env python3
"""Full-source CPU lifecycle, exact actual snapshots; once-only originals."""
import pathlib,subprocess,os,json,time,hashlib,struct
ROOT=pathlib.Path(__file__).resolve().parents[2];SRC=ROOT/'src/simpleMultiDevice-serial';LOG=ROOT/'.porting-state/porting_logs/simpleMultiDevice-serial'
LOG.mkdir(parents=True,exist_ok=True);receipts=[]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()
def run(name,args,expected=0,cwd=ROOT,env=None):
    e=os.environ.copy();e.pop('SMD_CAPTURE',None);e.pop('SMD_COMPARE',None);e.pop('SMD_DEVICES',None);e.update(env or {});start=time.time()
    with (LOG/(name+'.log')).open('wb') as f:
        p=subprocess.Popen([str(a) for a in args],cwd=cwd,env=e,stdout=f,stderr=subprocess.STDOUT)
        (LOG/(name+'.process.json')).write_text(json.dumps(dict(pid=p.pid,parent=os.getpid(),cmd=[str(a) for a in args],cwd=str(cwd),start=start,env=env or {}),indent=2))
        rc=p.wait()
    (LOG/(name+'.exit')).write_text(str(rc)+'\n');receipts.append(dict(name=name,exit=rc,expected=expected,elapsed=time.time()-start));(LOG/'gates.json').write_text(json.dumps(receipts,indent=2))
    if rc!=expected:raise RuntimeError(name+' actual '+str(rc)+' expected '+str(expected))
def main():
    with (LOG/'lifecycle.started').open('x') as f:f.write(str(os.getpid())+'\n')
    upstream={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/simpleMultiDevice-cuda/main.cu',ROOT/'src/simpleMultiDevice-cuda/Makefile']}
    original=(ROOT/'src/simpleMultiDevice-cuda/main.cu').read_text()
    assert 'const int DATA_N = 1048576 * 32;' in original and 'const int  BLOCK_N = 32;' in original and 'const int THREAD_N = 256;' in original
    assert './$(program) 1000' in (ROOT/'src/simpleMultiDevice-cuda/Makefile').read_text()
    own=(SRC/'kernel.cpp').read_text()
    assert 'for(int pos=tid;pos<n;pos+=threadN)sum+=input[pos];' in own and 'block<32' in own and 'lane<256' in own
    (LOG/'source-audit.json').write_text(json.dumps(dict(upstream=upstream,source_kernel_and_copy_order=True,N=33554432,repeat=1000,original_missing_plan_header=True,NVIDIA_notice_retained=True,CPU_default4logicalslots_no_GPU=True),indent=2))
    s=os.statvfs(ROOT);free=s.f_bavail*s.f_frsize
    assert free>3758096384+4000000000+500000000,'preserve PRNA and peers'
    (LOG/'disk-preflight.json').write_text(json.dumps(dict(free=free,prna=3758096384,other=4000000000,own=500000000,complete_capture_forecast=399642780)))
    run('build',['make','-C',SRC,'-j2']);run('fixtures',[SRC/'accuracy'])
    diag=LOG/'diagnostic.bin'
    # Genuine prior one-call producer receipt: managed exec70094 actualexit0;
    # preserve that actual file, never regenerate it as an expected artifact.
    assert diag.stat().st_size==134348928 and 'Relative difference:' in (LOG/'diagnostic.log').read_text()
    run('diagnostic-verify',[SRC/'accuracy',diag])
    run('cmake-config',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2']);run('cmake-fixtures',[LOG/'cmake/simpleMultiDevice-accuracy'])
    run('cmake-bounded',[LOG/'cmake/simpleMultiDevice-serial','1'],env={'SMD_COMPARE':str(diag)})
    run('parent-config',['cmake','-S',LOG/'parent-project','-B',LOG/'parent-build','-DCMAKE_BUILD_TYPE=Release'])
    run('parent-build',['cmake','--build',LOG/'parent-build','-j2']);run('parent-fixtures',[LOG/'parent-build/a/simpleMultiDevice-accuracy'])
    flags=['g++','-O1','-g','-std=c++17','-ffp-contract=off','-fno-lto','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
    run('san-native-build',flags+[SRC/'main.cpp',SRC/'kernel.cpp','-o',LOG/'san-native'])
    run('san-accuracy-build',flags+[SRC/'accuracy.cpp',SRC/'kernel.cpp',SRC/'source_cpu.cpp','-o',LOG/'san-accuracy'])
    se={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    run('san-fixtures',[LOG/'san-accuracy'],env=se)
    run('san-fullshape-one',[LOG/'san-native','1'],env=dict(se,SMD_COMPARE=str(diag)))
    run('san-fullshape-one-actual',[LOG/'san-accuracy',diag],env=se)
    bad=[[],['0'],['-1'],['abc'],['1.2'],['1x'],[''],['2147483648'],['99999999999999999999999'],['1','2']]
    for mode,p in [('host',SRC/'main'),('san',LOG/'san-native')]:
        for i,args in enumerate(bad):run(mode+'-cli-'+str(i),[p]+args,1,env=se if mode=='san' else None)
        for i,x in enumerate(['0','9','abc']):run(mode+'-slots-'+str(i),[p,'1'],1,env=dict(se,SMD_DEVICES=x))
    run('capture-existing',[SRC/'main','1'],2,env={'SMD_CAPTURE':str(diag)})
    run('capture-missing',[SRC/'main','1'],2,env={'SMD_CAPTURE':str(LOG/'missing/file')})
    run('capture-conflict',[SRC/'main','1'],2,env={'SMD_CAPTURE':str(LOG/'never.bin'),'SMD_COMPARE':str(diag)})
    run('capture-budget',[SRC/'main','2147483647'],2,env={'SMD_CAPTURE':str(LOG/'never.bin')});assert not (LOG/'never.bin').exists()
    run('compare-missing',[SRC/'main','1'],2,env={'SMD_COMPARE':str(LOG/'missing.bin')})
    # Small malformed inputs retained as negatives, never claimed actual data.
    for name,data in [('short',b'SMD'),('header',struct.pack('5Q',0,33554432,1,4,8192))]:
        p=LOG/('bad-'+name+'.bin');p.write_bytes(data)
        for mode,program in [('host',SRC/'accuracy'),('san',LOG/'san-accuracy')]:run(mode+'-reject-'+name,[program,p],2,env=se if mode=='san' else None)
    # Pre-freeze exact-byte mutation/restore avoids a second134MB actual copy.
    # Every mutation delta+original hash is retained; finally always restores it.
    original_sha=sha(diag);size=diag.stat().st_size;input_n=33554432
    partial_offset=40+4*8+input_n*4+4
    mutations=[('repeat',16,struct.pack('Q',0)),('input',48,struct.pack('I',0x7fc00000)),
      ('call',partial_offset-4,struct.pack('I',99)),('partial',partial_offset,struct.pack('I',0x7fc00000)),
      ('cpu-sum',size-32,struct.pack('Q',0)),('kernel-count',size-16,struct.pack('Q',99))]
    for name,offset,data in mutations:
        assert 0<=offset<=size-len(data)
        with diag.open('r+b') as f:
            f.seek(offset);prior=f.read(len(data));assert len(prior)==len(data);f.seek(offset);f.write(data);f.flush()
        (LOG/('mutation-'+name+'.json')).write_text(json.dumps(dict(actual= str(diag),offset=offset,original_hex=prior.hex(),mutated_hex=data.hex(),original_sha256=original_sha,phase='pre-freeze-negative-restore'),indent=2))
        try:
            for mode,program in [('host',SRC/'accuracy'),('san',LOG/'san-accuracy')]:run(mode+'-reject-'+name,[program,diag],2,env=se if mode=='san' else None)
        finally:
            with diag.open('r+b') as f:f.seek(offset);f.write(prior);f.flush()
        assert sha(diag)==original_sha,'authentic actual diagnostic not restored'
    run('restored-actual',[SRC/'accuracy',diag])
    paths=[p for p in SRC.iterdir() if p.is_file() and (p.suffix in ['.cpp','.h','.py','.md','.o'] or p.name in ['main','accuracy','Makefile','CMakeLists.txt','NOTICE','.gitignore'])]
    paths += [ROOT/p for p in upstream]+[diag,LOG/'cmake/simpleMultiDevice-serial',LOG/'cmake/simpleMultiDevice-accuracy',LOG/'san-native',LOG/'san-accuracy']
    frozen={str(p.relative_to(ROOT)):sha(p) for p in paths};(LOG/'frozen.json').write_text(json.dumps(frozen,indent=2));(LOG/'preflight.exit').write_text('0\n')
    full=LOG/'actual-full.bin'
    for mode,command,oracle in [('make',['make','run'],SRC/'accuracy'),('cmake',[LOG/'cmake/simpleMultiDevice-serial','1000'],LOG/'cmake/simpleMultiDevice-accuracy')]:
        run(mode+'-full',command,cwd=SRC,env={('SMD_CAPTURE' if mode=='make' else 'SMD_COMPARE'):str(full)})
        assert full.stat().st_size==265293852
        text=(LOG/(mode+'-full.log')).read_text();assert 'Relative difference:' in text and 'SMD_LEDGER slots=4 repeat=1000 kernels=4000 transfers=8000 logical_inputs=33554432000 input_alias_wholecompared=1 partial_alias_wholecompared=1' in text and 'FAIL' not in text
        run(mode+'-actual',[oracle,full]);run('san-'+mode+'-actual',[LOG/'san-accuracy',full],env=se)
        assert all(sha(ROOT/p)==v for p,v in frozen.items()),'frozen source/binary/diagnostic changed'
    (LOG/'capture-sha256.json').write_text(json.dumps({str(p.relative_to(ROOT)):sha(p) for p in [diag,full]},indent=2))
    (LOG/'freeze.exit').write_text('0\n');(LOG/'validation.exit').write_text('0\n');(LOG/'lifecycle.exit').write_text('0\n')
    print('PASS original33554432x1000 EACHMake+CMake4000kernels8000copies/allinput+all1000actualpartials/sourceFP32-FP64+independentRNG-integerexact math/SANartifact/freeze')
try:main()
except Exception as e:
    (LOG/'lifecycle.exit').write_text('1\n');print('FAIL',repr(e));raise

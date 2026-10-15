#!/usr/bin/env python3
"""Prerequisites then one original1000 run; no repeated full native."""
import pathlib,subprocess,os,json,time,hashlib,struct
ROOT=pathlib.Path(__file__).resolve().parents[2];SRC=ROOT/'src/atomicAggregate-serial';LOG=ROOT/'.porting-state/porting_logs/atomicAggregate-serial'
LOG.mkdir(parents=True,exist_ok=True);receipts=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(name,args,expected=0,cwd=ROOT,env=None):
    e=os.environ.copy();e.pop('AGG_CAPTURE',None);e.pop('AGG_COMPARE',None);e.update(env or {});t=time.time()
    with (LOG/(name+'.log')).open('wb') as f:
        p=subprocess.Popen([str(x) for x in args],cwd=cwd,env=e,stdout=f,stderr=subprocess.STDOUT)
        (LOG/(name+'.process.json')).write_text(json.dumps(dict(pid=p.pid,parent=os.getpid(),cmd=[str(x) for x in args],cwd=str(cwd),env=env or {},start=t),indent=2))
        rc=p.wait()
    (LOG/(name+'.exit')).write_text(str(rc)+'\n');receipts.append(dict(name=name,exit=rc,expected=expected,elapsed=time.time()-t));(LOG/'gates.json').write_text(json.dumps(receipts,indent=2))
    if rc!=expected:raise RuntimeError(name+' actual '+str(rc)+' expected '+str(expected))
def main():
    with (LOG/'lifecycle.started').open('x') as f:f.write(str(os.getpid())+'\n')
    upstream={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/atomicAggregate-cuda/main.cu',ROOT/'src/atomicAggregate-cuda/Makefile']}
    source=(ROOT/'src/atomicAggregate-cuda/main.cu').read_text()
    assert '__match_any_sync' in source and '__popc' in source and 'const int nBlocks = 65536;' in source and 'const int blockSize = 256;' in source
    assert './$(program) 1000' in (ROOT/'src/atomicAggregate-cuda/Makefile').read_text()
    own=(SRC/'warp.cpp').read_text()
    for token in ['masks[index]|=Word(1)<<lane','lane==leader[index]','state[index]+=popcount(masks[index])','returned[lane]=old[location[lane]]+popcount']:
        assert token in own,token
    (LOG/'source-audit.json').write_text(json.dumps(dict(upstream=upstream,stages='membership/leader/popcountreserve/broadcast/exclusiverank',P1='uint32ring/nativeexpectedhostwrapv/notundefinedCPUorGPUinternalparity'),indent=2))
    s=os.statvfs(ROOT);free=s.f_bavail*s.f_frsize;assert free>3758096384+4000000000+100000000,'disk reserve'
    (LOG/'disk-preflight.json').write_text(json.dumps(dict(free=free,prna=3758096384,others=4000000000,own=100000000)))
    run('build',['make','-C',SRC,'-j2']);run('fixtures',[SRC/'accuracy'])
    run('bounded',[SRC/'main','1'],env={'AGG_CAPTURE':str(LOG/'bounded.bin')})
    run('bounded-actual',[SRC/'accuracy',LOG/'bounded.bin'])
    run('cmake-config',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2']);run('cmake-fixtures',[LOG/'cmake/atomicAggregate-accuracy'])
    run('cmake-bounded',[LOG/'cmake/atomicAggregate-serial','1'],env={'AGG_COMPARE':str(LOG/'bounded.bin')})
    run('parent-config',['cmake','-S',LOG/'parent-project','-B',LOG/'parent-build','-DCMAKE_BUILD_TYPE=Release'])
    run('parent-build',['cmake','--build',LOG/'parent-build','-j2']);run('parent-fixtures',[LOG/'parent-build/a/atomicAggregate-accuracy'])
    flags=['g++','-O1','-g','-std=c++17','-fno-lto','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
    run('san-native-build',flags+[SRC/'main.cpp',SRC/'kernels.cpp',SRC/'warp.cpp','-o',LOG/'san-native'])
    run('san-accuracy-build',flags+['-fwrapv',SRC/'accuracy.cpp',SRC/'kernels.cpp',SRC/'warp.cpp',SRC/'source_control.cpp','-o',LOG/'san-accuracy'])
    se={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    run('san-fixtures',[LOG/'san-accuracy'],env=se)
    run('san-bounded',[LOG/'san-native','1'],env=dict(se,AGG_COMPARE=str(LOG/'bounded.bin')))
    run('san-bounded-actual',[LOG/'san-accuracy',LOG/'bounded.bin'],env=se)
    bad=[[],['0'],['-1'],['abc'],['1.2'],['1x'],[''],['2147483648'],['99999999999999999999999'],['1','2']]
    for mode,p in [('host',SRC/'main'),('san',LOG/'san-native')]:
        for i,args in enumerate(bad):run(mode+'-cli-'+str(i),[p]+args,1,env=se if mode=='san' else None)
    run('capture-existing',[SRC/'main','1'],2,env={'AGG_CAPTURE':str(LOG/'bounded.bin')})
    run('capture-open',[SRC/'main','1'],2,env={'AGG_CAPTURE':str(LOG/'missing/file')})
    run('capture-conflict',[SRC/'main','1'],2,env={'AGG_CAPTURE':str(LOG/'never.bin'),'AGG_COMPARE':str(LOG/'bounded.bin')})
    run('capture-budget',[SRC/'main','2147483647'],2,env={'AGG_CAPTURE':str(LOG/'never.bin')});assert not (LOG/'never.bin').exists()
    run('compare-missing',[SRC/'main','1'],2,env={'AGG_COMPARE':str(LOG/'missing.bin')})
    raw=(LOG/'bounded.bin').read_bytes()
    variants={'short':raw[:-1],'trailing':raw+b'X','magic':b'B'*8+raw[8:],
      'repeat':raw[:8]+struct.pack('Q',0)+raw[16:],
      'slots':raw[:32]+struct.pack('I',99)+raw[36:],
      'initial':raw[:36]+struct.pack('I',1)+raw[40:],
      'call':raw[:164]+struct.pack('I',99)+raw[168:],
      'state':raw[:168]+struct.pack('I',0)+raw[172:],
      'ticket':raw[:296]+struct.pack('I',0)+raw[300:]}
    for name,data in variants.items():
        p=LOG/('corrupt-'+name+'.bin');p.write_bytes(data)
        for mode,program in [('host',SRC/'accuracy'),('san',LOG/'san-accuracy')]:run(mode+'-reject-'+name,[program,p],2,env=se if mode=='san' else None)
    paths=[p for p in SRC.iterdir() if p.is_file() and (p.suffix in ['.cpp','.h','.py','.md','.o'] or p.name in ['main','accuracy','Makefile','CMakeLists.txt','LICENSE','.gitignore'])]
    paths += [ROOT/p for p in upstream]+[LOG/'cmake/atomicAggregate-serial',LOG/'cmake/atomicAggregate-accuracy',LOG/'san-native',LOG/'san-accuracy']
    frozen={str(p.relative_to(ROOT)):sha(p) for p in paths};(LOG/'frozen.json').write_text(json.dumps(frozen,indent=2))
    (LOG/'preflight.exit').write_text('0\n')
    capture=LOG/'full-actual.bin'
    run('make-full',['make','run'],cwd=SRC,env={'AGG_CAPTURE':str(capture)})
    text=(LOG/'make-full.log').read_text();assert text.splitlines().count('PASS')==6 and 'FAIL' not in text
    for slots in [32,16,8,4,2,1]:assert 'AGG_LEDGER slots='+str(slots)+' kernels=1000 warps=524288000 lane_visits=16777216000 ' in text
    assert capture.stat().st_size==1044308
    for mode,p in [('host',SRC/'accuracy'),('cmake',LOG/'cmake/atomicAggregate-accuracy'),('san',LOG/'san-accuracy')]:run(mode+'-full-actual',[p,capture],env=se if mode=='san' else None)
    assert all(sha(ROOT/p)==v for p,v in frozen.items()),'frozen source/binary changed'
    (LOG/'capture-sha256.json').write_text(json.dumps({str(capture.relative_to(ROOT)):sha(capture)},indent=2))
    (LOG/'freeze.exit').write_text('0\n');(LOG/'validation.exit').write_text('0\n');(LOG/'lifecycle.exit').write_text('0\n')
    print('PASS original1000 all6cases/6000kernels/3145728000warpsteps/100663296000logical-lanes; fullactualsourcewrapv+wide-ring-ticketmath/freeze; CMakeSANboundednative+fullartifact')
try:main()
except Exception as e:
    (LOG/'lifecycle.exit').write_text('1\n');print('FAIL',repr(e));raise

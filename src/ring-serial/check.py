#!/usr/bin/env python3
"""Bounded gates then original14sizes100sweeps for1and2slots, once per build."""
import pathlib,subprocess,os,json,time,hashlib,struct
ROOT=pathlib.Path(__file__).resolve().parents[2];SRC=ROOT/'src/ring-serial';LOG=ROOT/'.porting-state/porting_logs/ring-serial'
LOG.mkdir(parents=True,exist_ok=True);receipts=[]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()
def run(name,args,expected=0,cwd=ROOT,env=None):
    e=os.environ.copy();e.pop('RING_CAPTURE',None);e.pop('RING_COMPARE',None);e.pop('RING_DEVICES',None);e.update(env or {})
    t=time.time()
    with (LOG/(name+'.log')).open('wb') as f:
        p=subprocess.Popen([str(a) for a in args],cwd=cwd,env=e,stdout=f,stderr=subprocess.STDOUT)
        (LOG/(name+'.process.json')).write_text(json.dumps(dict(pid=p.pid,parent=os.getpid(),command=[str(a) for a in args],cwd=str(cwd),start=t,env=env or {}),indent=2))
        rc=p.wait()
    (LOG/(name+'.exit')).write_text(str(rc)+'\n');receipts.append(dict(name=name,exit=rc,expected=expected,elapsed=time.time()-t))
    (LOG/'gates.json').write_text(json.dumps(receipts,indent=2))
    if rc!=expected:raise RuntimeError(name+' actual '+str(rc)+' expected '+str(expected))
def main():
    with (LOG/'lifecycle.started').open('x') as f:f.write(str(os.getpid())+'\n')
    upstream={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'src/ring-cuda/main.cu',ROOT/'src/ring-cuda/Makefile']}
    original=(ROOT/'src/ring-cuda/main.cu').read_text()
    assert 'device_ptr[ ( i+1 ) % num_devices ]' in original
    assert './$(program) 1 67108864 100' in (ROOT/'src/ring-cuda/Makefile').read_text()
    own=(SRC/'main.cpp').read_text()
    assert 'serial_copy(device[(i+1)%devices].data(),device[i].data(),bytes)' in own and 'next_buffer' not in own
    (LOG/'source-audit.json').write_text(json.dumps(dict(upstream=upstream,source_copy_sequence=True,single_alias_P1=True,original_recipe=True),indent=2))
    stat=os.statvfs(ROOT);free=stat.f_bavail*stat.f_frsize
    assert free>3758096384+4000000000+500000000,'disk preflight preserve PRNA and other forecasts'
    (LOG/'disk-preflight.json').write_text(json.dumps(dict(free=free,prna=3758096384,other=4000000000,own=500000000)))
    run('build',['make','-C',SRC,'-j2']);run('fixtures',[SRC/'accuracy'])
    run('cmake-config',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2']);run('cmake-fixtures',[LOG/'cmake/ring-accuracy'])
    run('parent-config',['cmake','-S',LOG/'parent-project','-B',LOG/'parent-build','-DCMAKE_BUILD_TYPE=Release'])
    run('parent-build',['cmake','--build',LOG/'parent-build','-j2']);run('parent-fixtures',[LOG/'parent-build/a/ring-accuracy'])
    flags=['g++','-O1','-g','-std=c++17','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
    for name,mainfile in [('san-native','main.cpp'),('san-accuracy','accuracy.cpp')]:run(name+'-build',flags+[SRC/mainfile,SRC/'copy.cpp','-o',LOG/name])
    se={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    run('san-fixtures',[LOG/'san-accuracy'],env=se)
    run('bounded',[SRC/'main','1','4096','3'],env={'RING_CAPTURE':str(LOG/'bounded.bin'),'RING_DEVICES':'2'})
    run('bounded-actual',[SRC/'accuracy',LOG/'bounded.bin'])
    for slots in [1,2,3,8]:
        run('san-bounded-'+str(slots),[LOG/'san-native','1','4096','3'],env=dict(se,RING_COMPARE=str(LOG/'bounded.bin'),RING_DEVICES=str(slots)))
    run('san-bounded-actual',[LOG/'san-accuracy',LOG/'bounded.bin'],env=se)
    bad=[[],['0','64','1'],['-1','64','1'],['2','1','1'],['1','64','0'],['1','64','abc'],['1','64','1.2'],['1x','64','1'],['1','2147483648','1'],['1','64','2147483648'],['1','64',''],['1','64','1','2']]
    for mode,p in [('host',SRC/'main'),('san',LOG/'san-native')]:
        for i,args in enumerate(bad):run(mode+'-cli-'+str(i),[p]+args,1,env=se if mode=='san' else None)
        for slots in ['0','9','abc','2147483648']:run(mode+'-slots-'+slots,[p,'1','64','1'],1,env=dict(se,RING_DEVICES=slots))
    run('counter-overflow',[SRC/'main','1','2147483647','2147483647'],1,env={'RING_DEVICES':'8'})
    run('capture-existing',[SRC/'main','1','4096','3'],2,env={'RING_CAPTURE':str(LOG/'bounded.bin')})
    run('capture-missing',[SRC/'main','1','64','3'],2,env={'RING_CAPTURE':str(LOG/'missing/file')})
    run('capture-conflict',[SRC/'main','1','64','3'],2,env={'RING_CAPTURE':str(LOG/'never.bin'),'RING_COMPARE':str(LOG/'bounded.bin')})
    run('capture-budget',[SRC/'main','1','2147483647','1'],2,env={'RING_CAPTURE':str(LOG/'never.bin')});assert not (LOG/'never.bin').exists()
    run('compare-missing',[SRC/'main','1','64','3'],2,env={'RING_COMPARE':str(LOG/'missing.bin')})
    run('compare-shape',[SRC/'main','1','64','3'],2,env={'RING_COMPARE':str(LOG/'bounded.bin')})
    raw=(LOG/'bounded.bin').read_bytes()
    variants={'short':raw[:-1],'trailing':raw+b'X','magic':b'B'*8+raw[8:],'length':raw[:40]+struct.pack('Q',99)+raw[48:],'value':raw[:48]+struct.pack('i',99)+raw[52:]}
    for name,data in variants.items():
        p=LOG/('bad-'+name+'.bin');p.write_bytes(data)
        for mode,program in [('host',SRC/'accuracy'),('san',LOG/'san-accuracy')]:run(mode+'-reject-'+name,[program,p],2,env=se if mode=='san' else None)
    paths=[p for p in SRC.iterdir() if p.is_file() and (p.suffix in ['.cpp','.h','.py','.md','.o'] or p.name in ['main','accuracy','Makefile','CMakeLists.txt','LICENSE','.gitignore'])]
    paths += [ROOT/p for p in upstream]+[LOG/'cmake/ring-serial',LOG/'cmake/ring-accuracy',LOG/'san-native',LOG/'san-accuracy']
    frozen={str(p.relative_to(ROOT)):sha(p) for p in paths};(LOG/'frozen.json').write_text(json.dumps(frozen,indent=2))
    capture=LOG/'actual-full.bin'
    for mode,program,oracle in [('make',None,SRC/'accuracy'),('cmake',LOG/'cmake/ring-serial',LOG/'cmake/ring-accuracy')]:
        for slots in [1,2]:
            name=mode+'-slots'+str(slots)
            env={'RING_DEVICES':str(slots),('RING_CAPTURE' if mode=='make' and slots==1 else 'RING_COMPARE'):str(capture)}
            command=['make','run'] if program is None else [program,'1','67108864','100']
            run(name,command,cwd=SRC,env=env)
            text=(LOG/(name+'.log')).read_text()
            assert text.count('PASS\n')==14 and 'FAIL' not in text
            lines=[s for s in text.splitlines() if s.startswith('COPY_LEDGER ')];assert len(lines)==14
            lengths=[4**i for i in range(14)]
            for line,n in zip(lines,lengths):
                assert 'length='+str(n)+' ' in line and 'slots='+str(slots)+' ' in line and 'physical='+str(100*slots)+' ' in line and 'aliases_checked=1' in line,line
            run(name+'-actual',[oracle,capture])
            assert all(sha(ROOT/p)==v for p,v in frozen.items()),'frozen source/binary changed'
    run('san-full-actual',[LOG/'san-accuracy',capture],env=se)
    assert capture.stat().st_size==357914092
    (LOG/'capture-sha256.json').write_text(json.dumps({str(capture.relative_to(ROOT)):sha(capture)},indent=2))
    (LOG/'freeze.exit').write_text('0\n');(LOG/'validation.exit').write_text('0\n');(LOG/'lifecycle.exit').write_text('0\n')
    print('PASS original14sizes100 EACHMake+CMake1and2logicalslots/8400exchangecalls/source+graph+allactualinteger/SANartifact/freeze')
try:main()
except Exception as e:
    (LOG/'lifecycle.exit').write_text('1\n');print('FAIL',repr(e));raise

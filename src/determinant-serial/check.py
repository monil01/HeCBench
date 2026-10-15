#!/usr/bin/env python3
"""Once-only managed lifecycle, authentic exits and complete original captures."""
import pathlib,subprocess,json,os,time,hashlib,struct,re,sys
ROOT=pathlib.Path(__file__).resolve().parents[2]
SRC=ROOT/'src/determinant-serial'
LOG=ROOT/'.porting-state/porting_logs/determinant-serial'
LOG.mkdir(parents=True,exist_ok=True)
receipts=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(name,args,expected=0,cwd=ROOT,env=None):
    begin=time.time();e=os.environ.copy();e.update(env or {})
    with (LOG/(name+'.log')).open('wb') as out:
        p=subprocess.Popen([str(a) for a in args],cwd=cwd,env=e,stdout=out,stderr=subprocess.STDOUT)
        (LOG/(name+'.process.json')).write_text(json.dumps(dict(pid=p.pid,parent=os.getpid(),argv=[str(a) for a in args],cwd=str(cwd),start=begin,env=env or {}),indent=2))
        rc=p.wait()
    (LOG/(name+'.exit')).write_text(str(rc)+'\n')
    receipts.append(dict(name=name,exit=rc,expected=expected,elapsed=time.time()-begin))
    (LOG/'gates.json').write_text(json.dumps(receipts,indent=2))
    if rc!=expected:raise RuntimeError(name+' actual '+str(rc)+' expected '+str(expected))
def main():
    with (LOG/'lifecycle.started').open('x') as f:f.write(str(os.getpid())+'\n')
    source=(ROOT/'src/determinant-cuda/main.cu').read_text()
    matrix=re.search(r'float h_A\[Nrows\*Ncols\] = \{([\s\S]*?)\n  \};',source).group(1)
    matrix=[float(x.strip()) for x in matrix.split(',')]
    owned=re.search(r'= \{([\s\S]*?)\n\};',(SRC/'input.cpp').read_text()).group(1)
    assert [float(x.strip()) for x in owned.split(',')]==matrix and len(matrix)==121
    assert './$(program) 1000' in (ROOT/'src/determinant-cuda/Makefile').read_text()
    assert './main 1000' in (SRC/'Makefile').read_text()
    disk=os.statvfs(ROOT);free=disk.f_bavail*disk.f_frsize
    assert free>3758096384+4000000000+20000000,'PRNA and peer reservations'
    (LOG/'disk-preflight.json').write_text(json.dumps(dict(free=free,prna_exclusive=3758096384,other_reserved=4000000000,own_budget=20000000)))
    run('build',['make','-C',SRC,'-j2'])
    run('fixtures',[SRC/'accuracy'])
    run('bounded',[SRC/'main','3'],env={'DETERMINANT_CAPTURE':str(LOG/'bounded.bin')})
    run('bounded-actual',[SRC/'accuracy',LOG/'bounded.bin'])
    run('cmake-configure',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2'])
    run('cmake-fixtures',[LOG/'cmake/determinant-accuracy'])
    run('parent-configure',['cmake','-S',LOG/'parent-project','-B',LOG/'parent-build','-DCMAKE_BUILD_TYPE=Release'])
    run('parent-build',['cmake','--build',LOG/'parent-build','-j2'])
    run('parent-fixtures',[LOG/'parent-build/det/determinant-accuracy'])
    flags=['g++','-O1','-g','-std=c++17','-ffp-contract=off','-fno-lto','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
    for name,mainfile in [('san-native','main.cpp'),('san-accuracy','accuracy.cpp')]:
        run(name+'-build',flags+[SRC/mainfile,SRC/'kernels.cpp',SRC/'input.cpp','-o',LOG/name])
    se={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    run('san-fixtures',[LOG/'san-accuracy'],env=se)
    bad=[[],['0'],['-1'],['abc'],['1.2'],['1x'],[''],['2147483648'],['99999999999999999999999'],['1','2']]
    for build,program in [('host',SRC/'main'),('san',LOG/'san-native')]:
        for i,args in enumerate(bad):run(build+'-cli-'+str(i),[program]+args,1,env=se if build=='san' else None)
    run('capture-existing',[SRC/'main','1'],2,env={'DETERMINANT_CAPTURE':str(LOG/'bounded.bin')})
    run('capture-open-fail',[SRC/'main','1'],2,env={'DETERMINANT_CAPTURE':str(LOG/'missing/file')})
    run('capture-budget',[SRC/'main','2147483647'],2,env={'DETERMINANT_CAPTURE':str(LOG/'never-created.bin')})
    assert not (LOG/'never-created.bin').exists()
    raw=(LOG/'bounded.bin').read_bytes()
    variants={'truncated':raw[:-1],'trailing':raw+b'X','magic':b'BAD!'+raw[4:],
      'input':raw[:16]+struct.pack('f',0)+raw[20:],
      'call':raw[:500]+struct.pack('I',99)+raw[504:],
      'info':raw[:504]+struct.pack('i',1)+raw[508:],
      'nonfinite':raw[:1040]+struct.pack('I',0x7fc00000)+raw[1044:],
      'diagonal':raw[:992]+struct.pack('f',0)+raw[996:]}
    for name,data in variants.items():
        p=LOG/('corrupt-'+name+'.bin');p.write_bytes(data)
        run('reject-'+name,[SRC/'accuracy',p],2)
        run('san-reject-'+name,[LOG/'san-accuracy',p],2,env=se)
    # Source and all test/build artifacts frozen BEFORE the full originals.
    paths=[p for p in SRC.iterdir() if p.is_file() and (p.suffix in ['.h','.cpp','.py','.md','.o'] or p.name in ['main','accuracy','Makefile','CMakeLists.txt','LICENSE','.gitignore'])]
    paths += [ROOT/'src/determinant-cuda/main.cu',ROOT/'src/determinant-cuda/Makefile',LOG/'san-native',LOG/'san-accuracy',LOG/'cmake/determinant-serial',LOG/'cmake/determinant-accuracy']
    frozen={str(p.relative_to(ROOT)):sha(p) for p in paths}
    (LOG/'frozen.json').write_text(json.dumps(frozen,indent=2))
    for mode,cmd,oracle in [('make',['make','run'],SRC/'accuracy'),('cmake',[LOG/'cmake/determinant-serial','1000'],LOG/'cmake/determinant-accuracy'),('san',[LOG/'san-native','1000'],LOG/'san-accuracy')]:
        capture=LOG/(mode+'-full.bin')
        run(mode+'-full',cmd,cwd=SRC,env=dict(se,DETERMINANT_CAPTURE=str(capture)) if mode=='san' else {'DETERMINANT_CAPTURE':str(capture)})
        text=(LOG/(mode+'-full.log')).read_text()
        assert text.count('PASS\n')==1 and 'FAIL' not in text and 'determinant = ' in text
        assert capture.stat().st_size==16+484+1000*544
        run(mode+'-full-actual',[oracle,capture],env=se if mode=='san' else None)
        if mode!='make':assert capture.read_bytes()==(LOG/'make-full.bin').read_bytes()
    assert all(sha(ROOT/p)==v for p,v in frozen.items()),'frozen source/binary changed'
    captures={p.name:sha(p) for p in LOG.glob('*-full.bin')}
    (LOG/'capture-sha256.json').write_text(json.dumps(captures,indent=2))
    (LOG/'freeze.exit').write_text('0\n')
    (LOG/'validation.exit').write_text('0\n')
    (LOG/'lifecycle.exit').write_text('0\n')
    print('PASS all original1000 Make+CMake+fullSAN allstates/sourceAPI/exactinteger/LD math, all gates closed')
try:main()
except Exception as e:
    (LOG/'lifecycle.exit').write_text('1\n');print('FAIL',repr(e));raise

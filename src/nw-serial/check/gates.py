#!/usr/bin/env python3
"""NW prerequisites only: never launches ./main 16384 10 100."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

SRC=Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/nw-serial'
FLAGS=['-std=c++17','-O3','-Wall','-Wextra','-fno-lto','-fno-tree-vectorize','-fno-tree-slp-vectorize','-I',str(ROOT/'src/nw-cuda')]
SAN=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
ENV=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
results=[]

def run(name,cmd,expected=0,env=None,cwd=None):
    with (LOG/f'{name}.log').open('w') as out:
        proc=subprocess.run([str(v) for v in cmd],cwd=cwd or SRC,env=env or ENV,
                            stdout=out,stderr=subprocess.STDOUT)
    (LOG/f'{name}.exit').write_text(str(proc.returncode)+'\n')
    assert proc.returncode==expected,f'{name}: actual exit {proc.returncode} vs expected {expected}; see log'
    results.append(dict(gate=name,command=[str(v) for v in cmd],cwd=str(cwd or SRC),
                        actual_exit=proc.returncode,expected_exit=expected))

def capture(name,binary,args):
    directory=Path(tempfile.mkdtemp(prefix=name+'-',dir=LOG))
    work=Path(tempfile.mkdtemp(prefix=name+'-work-',dir=LOG))
    run(name,[binary,*args],env=dict(ENV,NW_CAPTURE=str(directory)),cwd=work)
    run(name+'-independent',[LOG/'actual',directory,work/'result.txt'])
    return directory,work

def normal(s):
    return re.sub(r'\s+','',re.sub(r'//[^\n]*|/\*.*?\*/','',s,flags=re.S))

def main():
    LOG.mkdir(parents=True,exist_ok=True)
    omp=(ROOT/'src/nw-omp/nw.cpp').read_text()
    cuda=(ROOT/'src/nw-cuda/nw.cu').read_text()
    serial=(SRC/'nw.cpp').read_text()
    kernel=(SRC/'kernels.cpp').read_text()
    table=lambda s: normal(s[s.index('int blosum62['):s.index('};',s.index('int blosum62['))+2])
    assert table(omp)==table(cuda)==table(serial)
    canonical=(SRC/'check/oracle_table.h').read_text().replace('oracle_blosum','blosum62')
    assert table(omp)==table(canonical)
    # Existing serial tile/lane arithmetic was correct: movement is mechanical,
    # not an algorithm replacement. Compare its two complete team bodies to git.
    # Immutable original serial source, so this audit still works AFTER root
    # commits the repair (where HEAD:nw.cpp no longer contains the tile bodies).
    before=subprocess.check_output(['git','show','f03f0a810:src/nw-serial/nw.cpp'],cwd=ROOT,text=True)
    upper=before[before.index('        for (int bx'):before.index('\n      #ifdef DEBUG\n        printf("Processing lower-right')]
    upper=upper[:upper.rfind('\n      }')]
    lower=before[before.index('        for (int bx',before.index('Processing lower-right')):before.index('\n    end =')]
    lower=lower[:lower.rfind('\n      }')]
    lower=lower[:lower.rfind('\n      }')] if lower.endswith('\n    }\n') else lower
    # Extract kernel function outer team loop via balanced braces, not formatting.
    def loop_body(s,start):
        start=s.index('for (int bx',start); brace=s.index('{',start); depth=1; end=brace+1
        while depth:
            depth+=(s[end]=='{')-(s[end]=='}'); end+=1
        return normal(s[start:end])
    assert loop_body(before,0)==loop_body(kernel,0)
    assert loop_body(before,before.index('Processing lower-right'))==loop_body(kernel,kernel.index('void nw_lower'))
    assert 'omp_serial_stub' not in serial
    for s in (omp,cuda,serial):
        assert 'srand(7);' in s and 'int warmup = 100;' in s
        assert 'warmup + repeat' in s and 'rand() % 10 + 1' in s
    # Larger original authority preserved. Current OMP reduced recipe is recorded,
    # not modified and not misused as permission to shrink serial.
    assert './$(program) 16384 10 100' in (SRC/'Makefile').read_text()
    assert './$(program) 16384 10 100' in (ROOT/'src/nw-cuda/Makefile').read_text()
    history=subprocess.check_output(['git','show','2aacb0313^:src/nw-omp/Makefile'],cwd=ROOT,text=True)
    assert '16384 10 100' in history
    audit=dict(status='PASS',standard=[16384,10,100],warmups=100,
               authority='current CUDA + alternate OMP + pre-CPU-workaround OMP',
               current_omp_recipe='1024 10 10; later multicore workaround commit 2aacb0313',
               production='two complete existing serial logical-team loop bodies unchanged',
               cross_model='literal original CUDA reference.h nw_host full native memcmp plus complete manual source audit',
               sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [ROOT/'src/nw-omp/nw.cpp',ROOT/'src/nw-cuda/nw.cu',ROOT/'src/nw-cuda/reference.h']})
    (LOG/'source-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    results.append(dict(gate='source-and-larger-recipe-audit',status='PASS'))
    run('make-clean',['make','clean']); run('make-build',['make'])
    common=['kernels.cpp','trace.cpp']
    run('compile-fixtures',['g++',*FLAGS,'check/accuracy.cpp',*common,'-o',LOG/'accuracy'])
    run('math-fixtures',[LOG/'accuracy'])
    run('compile-actual-oracle',['g++',*FLAGS,'check/actual.cpp','-o',LOG/'actual'])
    run('compile-san-fixtures',['g++',*FLAGS,*SAN,'check/accuracy.cpp',*common,'-o',LOG/'accuracy-san'])
    run('san-fixtures',[LOG/'accuracy-san'])
    run('compile-san-driver',['g++',*FLAGS,*SAN,'-DTRACEBACK','nw.cpp',*common,'-o',LOG/'driver-san'])
    capture('san-native-fixture',LOG/'driver-san',['64','10','3'])
    run('cmake-configure',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2'])
    capture('cmake-native-fixture',LOG/'cmake/nw-serial',['64','10','3'])
    on=sorted(LOG.glob('cmake-native-fixture-*/final.i32'))[-1].parent
    run('cmake-no-trace-configure',['cmake','-S',SRC,'-B',LOG/'cmake-no-trace','-DNW_TRACEBACK=OFF'])
    run('cmake-no-trace-build',['cmake','--build',LOG/'cmake-no-trace','-j2'])
    off=Path(tempfile.mkdtemp(prefix='no-trace-capture-',dir=LOG))
    offwork=Path(tempfile.mkdtemp(prefix='no-trace-work-',dir=LOG))
    run('cmake-no-trace-native',[LOG/'cmake-no-trace/nw-serial','64','10','3'],
        env=dict(ENV,NW_CAPTURE=str(off)),cwd=offwork)
    assert not (offwork/'result.txt').exists()
    for name in ['initial.sparse.i32','sequences.i32','reference.i8','final.i32']:
        assert (on/name).read_bytes()==(off/name).read_bytes()
    results.append(dict(gate='trace-mode-does-not-change-any-numeric-field',status='PASS'))
    for n in [16,32,64,128]: capture('native-fixture-'+str(n),SRC/'main',[str(n),'10','3'])
    # Other source compile-time logical widths, all lane/barrier fixtures.
    for block in [8,32]:
        run('compile-block-'+str(block),['g++',*FLAGS,'-DRWG_SIZE='+str(block),
                                       'check/accuracy.cpp',*common,'-o',LOG/f'accuracy-block-{block}'])
        run('math-block-'+str(block),[LOG/f'accuracy-block-{block}'])
    invalid=[[],['16'],['16','10'],['16','10','1','extra'],['0','10','1'],['-16','10','1'],
             ['17','10','1'],['16','0','1'],['16','-1','1'],['16','10','0'],['16','10','-1'],
             ['16x','10','1'],['nan','10','1'],['999999999999999999999','10','1'],
             ['2147483647','10','1'],['46336','99999','1'],['16','10','2147483647']]
    for i,args in enumerate(invalid): run(f'cli-invalid-{i}',[SRC/'main',*args],1)
    run('cmake-cli-invalid',[LOG/'cmake/nw-serial','0','10','1'],1)
    run('compile-faults',['g++',*FLAGS,'-DTRACEBACK','nw.cpp',*common,'check/faults.cpp',
        '-Wl,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-o',LOG/'fault-driver'])
    for mode in ['malloc1','malloc2','malloc3','write','close']:
        directory=Path(tempfile.mkdtemp(prefix='fault-'+mode+'-',dir=LOG))
        work=Path(tempfile.mkdtemp(prefix='fault-work-',dir=LOG))
        run('fault-'+mode,[LOG/'fault-driver','16','10','1'],1,
            env=dict(ENV,NW_TEST_FAIL=mode,NW_CAPTURE=str(directory)),cwd=work)
    cap,work=capture('integrity-fixture',SRC/'main',['32','10','1'])
    run('capture-existing-guard',[SRC/'main','32','10','1'],1,env=dict(ENV,NW_CAPTURE=str(cap)),cwd=work)
    run('capture-missing-dir',[SRC/'main','16','10','1'],1,
        env=dict(ENV,NW_CAPTURE=str(LOG/'missing/capture')),cwd=work)
    run('capture-long-path',[SRC/'main','16','10','1'],1,env=dict(ENV,NW_CAPTURE='x'*4096),cwd=work)
    # Corrupt then restore ONLY this small private fixture, never a full snapshot.
    for filename,offset in [('sequences.i32',0),('reference.i8',34),('final.i32',136),('initial.sparse.i32',16)]:
        path=cap/filename; data=bytearray(path.read_bytes()); data[offset]^=1; path.write_bytes(data)
        run('independent-rejects-'+filename,[LOG/'actual',cap,work/'result.txt'],1)
        data[offset]^=1; path.write_bytes(data)
    fault=serial.replace('  printf("%s\\n", err ? "FAIL" : "PASS");',
                         '  err=1;\n  printf("%s\\n", err ? "FAIL" : "PASS");')
    assert fault!=serial
    (LOG/'fixture-native-mismatch.cpp').write_text(fault)
    run('compile-native-mismatch',['g++',*FLAGS,'-I',SRC,LOG/'fixture-native-mismatch.cpp',*common,'-o',LOG/'mismatch-driver'])
    run('native-mismatch-nonzero',[LOG/'mismatch-driver','16','10','1'],1,cwd=work)
    blocked=Path(tempfile.mkdtemp(prefix='trace-blocked-',dir=LOG)); (blocked/'result.txt').mkdir()
    run('trace-open-guard',[SRC/'main','16','10','1'],1,cwd=blocked)
    run('symbols',['nm','-C',SRC/'main'])
    symbols=(LOG/'symbols.log').read_text()
    assert ' T nw_upper(' in symbols and ' T nw_lower(' in symbols
    assert not re.search(r'omp_|GOMP_|cuda|pthread_create',symbols)
    results.append(dict(gate='external-two-phase-no-offload-symbols',status='PASS'))
    (LOG/'gates.json').write_text(json.dumps(dict(status='PASS',count=len(results),gates=results),indent=2)+'\n')
    print(f'All {len(results)} NW prerequisite gates PASS; full16384/10/100 not launched here')

if __name__=='__main__': main()

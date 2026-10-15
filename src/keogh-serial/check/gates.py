#!/usr/bin/env python3
"""Scoped prerequisites only. NEVER launches the full original standard."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

SRC=Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/keogh-serial'
FLAGS=['-std=c++17','-O3','-Wall','-Wextra','-fno-lto','-fno-tree-vectorize',
       '-fno-tree-slp-vectorize','-I',str(ROOT/'src/keogh-cuda')]
SAN=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
ENV=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
gates=[]

def run(name,cmd,expected=0,env=None):
    with (LOG/f'{name}.log').open('w') as out:
        proc=subprocess.run([str(v) for v in cmd],cwd=SRC,env=env or ENV,stdout=out,stderr=subprocess.STDOUT)
    (LOG/f'{name}.exit').write_text(str(proc.returncode)+'\n')
    assert proc.returncode==expected,f'{name}: actual {proc.returncode} expected {expected}; see log'
    gates.append(dict(gate=name,command=[str(v) for v in cmd],actual_exit=proc.returncode,expected_exit=expected))

def capture(name,binary,args):
    path=Path(tempfile.mkdtemp(prefix=name+'-',dir=LOG))
    run(name,[binary,*args],env=dict(ENV,KEOGH_CAPTURE=str(path)))
    run(name+'-independent',[LOG/'actual',path])
    return path

def body(s,signature):
    start=s.index('{',s.index(signature)); depth=1; end=start+1
    while depth:
        depth+=(s[end]=='{')-(s[end]=='}'); end+=1
    return re.sub(r'\s+','',s[start:end])

def main():
    LOG.mkdir(parents=True,exist_ok=True)
    omp=(ROOT/'src/keogh-omp/main.cpp').read_text()
    cuda=(ROOT/'src/keogh-cuda/main.cu').read_text()
    current=(SRC/'main.cpp').read_text()
    kernel=(SRC/'kernels.cpp').read_text()
    # Immutable original serial source baseline, stable AFTER coordinator commit.
    baseline=subprocess.check_output(['git','show','2ce8374e4:src/keogh-serial/main.cpp'],cwd=ROOT,text=True)
    assert body(baseline,'static void lb_keogh_serial')==body(kernel,'void lb_keogh_serial')
    for s in [omp,cuda]:
        assert 'srand(123);' in s and 'warmup' not in s
        assert 'upper*upper*(upper > 0) + lower*lower*(lower < 0)' in s
    assert '#include "reference.h"' in current
    for path in [SRC/'Makefile',ROOT/'src/keogh-omp/Makefile',ROOT/'src/keogh-cuda/Makefile']:
        assert '256 20000000 100' in path.read_text()
    assert '128 4096 10' in subprocess.check_output(['git','show','2ce8374e4:src/keogh-serial/Makefile'],cwd=ROOT,text=True)
    assert 'fabs(lb[i] - lb_h[i]) > 1e-2f' in current
    assert 'fast-math' not in (SRC/'Makefile').read_text()
    audit=dict(status='PASS',original_argv=[256,20000000,100],old_serial_argv=[128,4096,10],
               baseline='2ce8374e4',production_core='entire original serial function body byte-token identical',
               primary='OMP independent windows; ascending scalar float reduction',
               cuda='all 256 cache-publication lanes and tail source fields fixture-compared',
               no_invented_stages='source has no envelope builder, pruning, DTW solver or warmups',
               source_tolerance='absolute 1e-2f; additional bitwise CPU and independent theorem checks do not change it',
               sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in [ROOT/'src/keogh-omp/main.cpp',ROOT/'src/keogh-cuda/main.cu',ROOT/'src/keogh-cuda/reference.h']})
    (LOG/'source-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    gates.append(dict(gate='complete-source-and-standard-workload-audit',status='PASS'))
    run('make-clean',['make','clean']); run('make-build',['make'])
    run('compile-fixtures',['g++',*FLAGS,'check/accuracy.cpp','kernels.cpp','-o',LOG/'accuracy'])
    run('math-fixtures',[LOG/'accuracy'])
    run('compile-actual',['g++',*FLAGS,'check/actual.cpp','-o',LOG/'actual'])
    run('full-original-input-RNG-preflight',[LOG/'actual','--rng-preflight'])
    run('compile-san-fixtures',['g++',*FLAGS,*SAN,'check/accuracy.cpp','kernels.cpp','-o',LOG/'accuracy-san'])
    run('san-fixtures',[LOG/'accuracy-san'])
    run('compile-san-driver',['g++',*FLAGS,*SAN,'main.cpp','kernels.cpp','-o',LOG/'driver-san'])
    capture('san-driver-fixture',LOG/'driver-san',['17','533','3'])
    run('cmake-configure',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2'])
    cmake=capture('cmake-fixture',LOG/'cmake/keogh-serial',['256','1023','3'])
    native=capture('make-fixture',SRC/'main',['256','1023','3'])
    for path in native.iterdir(): require_equal=(path.read_bytes()==(cmake/path.name).read_bytes()); assert require_equal,path.name
    gates.append(dict(gate='Make-CMake-all-actual-fixture-bytes-identical',status='PASS'))
    for args in [[1,1,1],[1,257,3],[127,128,2],[128,384,3],[256,256,2],[257,1025,3]]:
        capture('native-shape-'+'-'.join(map(str,args)),SRC/'main',list(map(str,args)))
    invalid=[[],['1'],['1','2'],['1','2','3','4'],['0','1','1'],['-1','10','1'],
             ['2','1','1'],['1','0','1'],['1','2','0'],['1','2','-1'],['bad','2','1'],
             ['1x','2','1'],['1','bad','1'],['1','2','nan'],['999999999999999999','2','1']]
    for i,args in enumerate(invalid): run('cli-negative-'+str(i),[SRC/'main',*args],1)
    run('cmake-cli-negative',[LOG/'cmake/keogh-serial','2','1','1'],1)
    run('compile-faults',['g++',*FLAGS,'main.cpp','kernels.cpp','check/faults.cpp',
                        '-Wl,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-o',LOG/'fault-driver'])
    for mode in [f'malloc{i}' for i in range(1,8)]+['write','close']:
        directory=Path(tempfile.mkdtemp(prefix='fault-'+mode+'-',dir=LOG))
        run('fault-'+mode,[LOG/'fault-driver','3','17','1'],1,
            env=dict(ENV,KEOGH_TEST_FAIL=mode,KEOGH_CAPTURE=str(directory)))
    cap=capture('integrity-fixture',SRC/'main',['3','19','2'])
    run('existing-capture-guard',[SRC/'main','3','19','2'],1,env=dict(ENV,KEOGH_CAPTURE=str(cap)))
    run('missing-capture-dir',[SRC/'main','3','19','2'],1,env=dict(ENV,KEOGH_CAPTURE=str(LOG/'missing/capture')))
    run('long-capture-path',[SRC/'main','3','19','2'],1,env=dict(ENV,KEOGH_CAPTURE='x'*4096))
    for filename in ['shape.i32','subject.f32','avgs.f32','stds.f32','lower.f32','upper.f32','result.f32','source-reference.f32']:
        path=cap/filename; original=path.read_bytes(); data=bytearray(original); data[0]^=1; path.write_bytes(data)
        run('independent-corruption-'+filename,[LOG/'actual',cap],1)
        path.write_bytes(original)
    fault=current.replace('  bool ok = true;','  bool ok = false;')
    assert fault!=current
    (LOG/'fixture-native-fail.cpp').write_text(fault)
    run('compile-native-fail',['g++',*FLAGS,'-I',SRC,LOG/'fixture-native-fail.cpp','kernels.cpp','-o',LOG/'native-fail'])
    run('native-FAIL-exit-nonzero',[LOG/'native-fail','3','19','1'],1)
    run('symbols',['nm','-C',SRC/'main'])
    symbols=(LOG/'symbols.log').read_text()
    assert ' T lb_keogh_serial(' in symbols
    assert not re.search(r'GOMP_|omp_get_|pthread_create|cudaLaunch',symbols)
    gates.append(dict(gate='external-kernel-noLTO-no-offload-symbols',status='PASS'))
    (LOG/'gates.json').write_text(json.dumps(dict(status='PASS',count=len(gates),gates=gates),indent=2)+'\n')
    print(f'All {len(gates)} KEOGH prerequisites PASS; original256/20000000/100 NOT launched here')

if __name__=='__main__': main()

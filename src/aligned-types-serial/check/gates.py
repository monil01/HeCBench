#!/usr/bin/env python3
"""Scoped reproducible prerequisites. Never launches the original full native."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from validate import validate

SRC=Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/aligned-types-serial'
FLAGS=['-std=c++17','-O3','-Wall','-Wextra','-fno-lto','-fno-tree-vectorize',
       '-fno-tree-slp-vectorize','-fno-tree-loop-distribute-patterns']
SAN=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
ENV=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',
         UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
results=[]

def run(name,cmd,expected=0,env=None):
    with (LOG/f'{name}.log').open('w') as out:
        p=subprocess.run([str(v) for v in cmd],cwd=SRC,stdout=out,stderr=subprocess.STDOUT,
                         env=env or ENV)
    (LOG/f'{name}.exit').write_text(str(p.returncode)+'\n')
    assert p.returncode==expected, f'{name}: actual {p.returncode}, expected {expected}; see log'
    results.append(dict(gate=name,exit=p.returncode,expected=expected))

def normal(text):
    return re.sub(r'\s+','',re.sub(r'//[^\n]*|/\*.*?\*/','',text,flags=re.S))

def make_reference():
    """Host control from the ORIGINAL OMP source, not from repaired production."""
    original=(ROOT/'src/aligned-types-omp/main.cpp').read_text()
    lines=[]
    skip=False
    for line in original.splitlines(True):
        if skip or line.lstrip().startswith('#pragma omp'):
            skip=line.rstrip().endswith('\\')
            continue
        if '#include <omp.h>' not in line: lines.append(line)
    ref=''.join(lines)
    comparison=r'''
// Test-only observation; original full loops and host validator unchanged.
static unsigned sourceFamily=0;
static void compareSource(const unsigned char *actual,int size) {
  const char *dir=getenv("ALIGNED_TYPES_REFERENCE_CAPTURE");
  if(!dir) { fprintf(stderr,"Missing source capture path\n"); exit(1); }
  char path[4096]; snprintf(path,sizeof(path),"%s/output-%02u.bin",dir,sourceFamily++);
  FILE *f=fopen(path,"rb"); if(!f) { perror(path); exit(1); }
  unsigned char buffer[65536];
  for(int offset=0;offset<size;) {
    size_t n=size-offset<65536 ? size-offset : 65536;
    if(fread(buffer,1,n,f)!=n || memcmp(buffer,actual+offset,n)!=0) {
      fprintf(stderr,"Original source raw byte mismatch family=%u offset=%d\n",sourceFamily-1,offset);
      exit(1);
    }
    offset+=n;
  }
  if(fgetc(f)!=EOF || fclose(f)!=0) { fprintf(stderr,"Source shape/IO error\n"); exit(1); }
}
'''
    ref=ref.replace('template<class TData> int runTest(',comparison+'\ntemplate<class TData> int runTest(',1)
    ref=ref.replace('  int flag = testCPU(', '  compareSource(d_odata,memory_size);\n  int flag = testCPU(',1)
    assert ref.count('compareSource(d_odata,memory_size)')==1
    # Scope: generated artifacts live only in this worker's private logs.
    path=LOG/'source-control.cpp'
    path.write_text(ref)
    return path

def main():
    LOG.mkdir(parents=True,exist_ok=True)
    omp=(ROOT/'src/aligned-types-omp/main.cpp').read_text()
    cuda=(ROOT/'src/aligned-types-cuda/main.cu').read_text()
    types=(SRC/'types.h').read_text()
    def definitions(s):
        start=s.index('typedef unsigned char uchar_misaligned;')
        end=s.index('uint8_aligned;',start)+len('uint8_aligned;')
        return normal(s[start:end])
    assert definitions(types)==definitions(omp)
    canonical_cuda=re.sub(r'__align__\((\d+)\)',r'__attribute__((__aligned__(\1)))',cuda)
    assert definitions(types)==definitions(canonical_cuda)
    assert 'const int       MEM_SIZE = 50000000;' in omp
    assert 'const int NUM_ITERATIONS = 1000;' in omp
    assert 'd_odata[pos] = d_idata[pos];' in cuda
    assert 'for (int pos = 0; pos < numElements; pos++)' in omp
    assert 'reinterpret_cast<TData*>(d_odata)[pos] =' in omp
    kernel=(SRC/'kernels.cpp').read_text()
    assert 'output[pos] = input[pos]' in kernel
    assert 'memcpy' not in kernel
    assert kernel.count('COPY_IMPL(')==14 # definition and thirteen concrete families
    source_audit=dict(status='PASS',types='all OMP definitions identical; CUDA alignment spelling normalized',
                      kernel='all thirteen source typed assignments retained',
                      omp_sha256=hashlib.sha256(omp.encode()).hexdigest(),
                      cuda_sha256=hashlib.sha256(cuda.encode()).hexdigest(),
                      argv=[],memory_size=49999872,physical_calls=13000)
    (LOG/'source-audit.json').write_text(json.dumps(source_audit,indent=2)+'\n')
    results.append(dict(gate='manual-and-mechanical-source-audit',status='PASS'))
    run('make-clean',['make','clean'])
    run('make-build',['make'])
    run('compile-fixtures',['g++',*FLAGS,'check/accuracy.cpp','kernels.cpp','-o',LOG/'accuracy'])
    run('math-fixtures',[LOG/'accuracy'])
    run('compile-san',['g++',*FLAGS,*SAN,'check/accuracy.cpp','kernels.cpp','-o',LOG/'accuracy-san'])
    run('san-fixtures',[LOG/'accuracy-san'])
    run('cmake-configure',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2'])
    run('cli-extra-make',[SRC/'main','1'],1)
    run('cli-extra-cmake',[LOG/'cmake/aligned-types-serial','1'],1)
    run('cmake-linked-fixtures',['g++',*FLAGS,'check/accuracy.cpp',
        LOG/'cmake/CMakeFiles/aligned-types-serial.dir/kernels.cpp.o','-o',LOG/'accuracy-cmake'])
    run('cmake-fixtures',[LOG/'accuracy-cmake'])
    # Explicit fixture-only shape/repetition, NEVER used as original native evidence.
    small=(SRC/'main.cpp').read_text().replace('MEM_SIZE = 50000000','MEM_SIZE = 4099')
    small=small.replace('NUM_ITERATIONS = 1000','NUM_ITERATIONS = 3')
    (LOG/'fixture-driver.cpp').write_text(small)
    run('compile-fixture-driver',['g++',*FLAGS,'-I',SRC,LOG/'fixture-driver.cpp','kernels.cpp',
                                 '-o',LOG/'fixture-driver'])
    capture=LOG/'fixture-capture'; capture.mkdir(exist_ok=True)
    # Re-running gates does not overwrite any old observation.
    suffix=0
    while any(capture.iterdir()):
        suffix+=1; capture=LOG/f'fixture-capture-{suffix}'; capture.mkdir(exist_ok=True)
    env=dict(ENV,ALIGNED_TYPES_CAPTURE=str(capture))
    run('fixture-driver',[LOG/'fixture-driver'],env=env)
    check=validate(capture,4096)
    (LOG/'fixture-byte-validation.json').write_text(json.dumps(check,indent=2)+'\n')
    results.append(dict(gate='independent-all-fixture-bytes',status='PASS'))
    bad=LOG/('negative-capture-'+str(suffix))
    if bad.exists():
        suffix+=1; bad=LOG/('negative-capture-'+str(suffix))
    shutil.copytree(capture,bad)
    for filename,offset in [('input.bin',0),('output-08.bin',11),('output-07.bin',4095)]:
        path=bad/filename
        data=bytearray(path.read_bytes()); data[offset]^=1; path.write_bytes(data)
        try:
            validate(bad,4096)
        except AssertionError:
            results.append(dict(gate='independent-rejects-'+filename,status='PASS'))
        else:
            raise AssertionError('independent oracle accepted corruption')
        data[offset]^=1; path.write_bytes(data)
    path=bad/'output-08.bin'
    data=bytearray(path.read_bytes()); data[12]^=1; path.write_bytes(data)
    validate(bad,4096)
    results.append(dict(gate='independent-padding-is-unspecified',status='PASS'))
    ref=make_reference()
    run('compile-source-control',['g++',*FLAGS,ref,'-o',LOG/'source-control'])
    smallref=ref.read_text().replace('MEM_SIZE = 50000000','MEM_SIZE = 4099')
    smallref=smallref.replace('NUM_ITERATIONS = 1000','NUM_ITERATIONS = 3')
    (LOG/'fixture-source-control.cpp').write_text(smallref)
    run('compile-fixture-source-control',['g++',*FLAGS,LOG/'fixture-source-control.cpp','-o',LOG/'fixture-source-control'])
    run('source-fixture-comparison',[LOG/'fixture-source-control'],
        env=dict(ENV,ALIGNED_TYPES_REFERENCE_CAPTURE=str(capture)))
    run('compile-san-driver',['g++',*FLAGS,*SAN,'-I',SRC,LOG/'fixture-driver.cpp',
                            'kernels.cpp','-o',LOG/'fixture-driver-san'])
    run('san-driver',[LOG/'fixture-driver-san'])
    run('compile-fault-driver',['g++',*FLAGS,'-I',SRC,LOG/'fixture-driver.cpp','kernels.cpp',
        'check/faults.cpp','-Wl,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-o',LOG/'fault-driver'])
    for mode in ['malloc1','malloc2','write','close']:
        directory=LOG/f'fault-{mode}-{suffix}'; directory.mkdir(exist_ok=True)
        while any(directory.iterdir()):
            suffix+=1; directory=LOG/f'fault-{mode}-{suffix}'; directory.mkdir(exist_ok=True)
        run('fault-'+mode,[LOG/'fault-driver'],1,
            env=dict(ENV,ALIGNED_TEST_FAIL=mode,ALIGNED_TYPES_CAPTURE=str(directory)))
    run('capture-existing-no-overwrite',[LOG/'fixture-driver'],1,env=env)
    run('capture-missing-dir',[LOG/'fixture-driver'],1,
        env=dict(ENV,ALIGNED_TYPES_CAPTURE=str(LOG/'does-not-exist/capture')))
    run('capture-long-path',[LOG/'fixture-driver'],1,env=dict(ENV,ALIGNED_TYPES_CAPTURE='x'*4096))
    run('symbol-proof',['nm','-C',SRC/'main'])
    symbols=(LOG/'symbol-proof.log').read_text()
    assert len(re.findall(r' T copyElements\(',symbols))==13
    run('kernel-disassembly',['objdump','-d','-C',SRC/'kernels.o'])
    disassembly=(LOG/'kernel-disassembly.log').read_text()
    # GCC may lower a single 16/32-byte C++ aggregate assignment with XMM moves,
    # even with both loop and SLP vectorizers disabled. These are not authored
    # SIMD or multiple-element vectorization. Reject vector arithmetic/wide ISA.
    assert not re.search(r'\b(?:ymm|zmm)\d+\b',disassembly)
    for line in disassembly.splitlines():
        if re.search(r'\bxmm\d+\b',line):
            assert re.search(r'\bmov(?:dqa|dqu|aps|ups)\b',line), line
    assert not re.search(r'_mm|immintrin|vector_size|omp_|#pragma',kernel)
    results.append(dict(gate='thirteen-external-scalar-copy-symbols',status='PASS'))
    run('caller-disassembly',['objdump','-drC',SRC/'main.o'])
    calls=(LOG/'caller-disassembly.log').read_text()
    assert calls.count('0x3e8')==13, 'all thirteen 1000-call loops must survive compilation'
    results.append(dict(gate='all-thirteen-1000-call-loops-retained',status='PASS'))
    (LOG/'gates.json').write_text(json.dumps(dict(status='PASS',gates=results,count=len(results)),indent=2)+'\n')
    print(f'Prerequisites PASS: {len(results)} gates; original full native NOT launched here')

if __name__=='__main__':
    main()

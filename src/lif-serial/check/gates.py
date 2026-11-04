#!/usr/bin/env python3
"""Prerequisites only; never runs the original10000/32/30000 standard."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

SRC=Path(__file__).resolve().parents[1]
ROOT=SRC.parents[1]
LOG=ROOT/'.porting-state/porting_logs/lif-serial'
FLAGS=['-std=c++17','-O3','-Wall','-Wextra','-fno-lto','-fno-tree-vectorize','-fno-tree-slp-vectorize']
SAN=['-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-pie','-no-pie']
ENV=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
gates=[]

def run(name,cmd,expected=0,env=None):
    with (LOG/f'{name}.log').open('w') as out:
        proc=subprocess.run([str(v) for v in cmd],cwd=SRC,env=env or ENV,stdout=out,stderr=subprocess.STDOUT)
    (LOG/f'{name}.exit').write_text(str(proc.returncode)+'\n')
    assert proc.returncode==expected,f'{name} actualexit{proc.returncode} expected{expected}; see log'
    gates.append(dict(gate=name,command=[str(v) for v in cmd],actual_exit=proc.returncode,expected_exit=expected))

def capture(name,binary,args):
    path=Path(tempfile.mkdtemp(prefix=name+'-',dir=LOG))
    run(name,[binary,*args],env=dict(ENV,LIF_CAPTURE=str(path)))
    run(name+'-all-actual-source-model-math',[LOG/'actual',path])
    return path

def body(s,signature):
    start=s.index('{',s.index(signature)); depth=1; end=start+1
    while depth:
        depth+=(s[end]=='{')-(s[end]=='}'); end+=1
    return re.sub(r'\s+','',s[start:end])

def main():
    LOG.mkdir(parents=True,exist_ok=True)
    omp=(ROOT/'src/lif-omp/main.cpp').read_text()
    cuda=(ROOT/'src/lif-cuda/main.cu').read_text()
    serial=(SRC/'main.cpp').read_text(); kernel=(SRC/'kernels.cpp').read_text()
    baseline=subprocess.check_output(['git','show','f2eff678b:src/lif-serial/main.cpp'],cwd=ROOT,text=True)
    assert body(baseline,'void test')==body(kernel,'void test')
    omp_no_pragma='\n'.join(line for line in omp.splitlines() if not line.lstrip().startswith('#pragma'))
    assert body(omp_no_pragma,'void test')==body(kernel,'void test')
    # CUDA valid-lane body equals the same source operations/indexing. Only
    # logical-grid guard/declaration and read-only restrict spelling differ.
    cuda_body=body(cuda,'void lif')
    assert 'if(i<numNeurons)' in cuda_body and 'voltage>1.f' in cuda_body
    assert '-expm1f(-dt/tau_rc)*(current-voltage)' in cuda_body
    assert 'tau_ref+dt*(1.f-(voltage-1.f)/dV)' in cuda_body
    assert body(cuda,'if (i < numNeurons)')==body(kernel,'for (size_t i'), 'all CUDA valid-lane operations must match'
    assert (SRC/'reference.h').read_bytes()==(ROOT/'src/lif-cuda/reference.h').read_bytes()
    for path in [SRC/'Makefile',ROOT/'src/lif-omp/Makefile',ROOT/'src/lif-cuda/Makefile']:
        assert '10000 32 30000' in path.read_text()
    assert '256 8 32' in subprocess.check_output(['git','show','f2eff678b:src/lif-serial/Makefile'],cwd=ROOT,text=True)
    assert 'fabsf(reftime_on_spike[i] - reftime_on_spike_host[i]) > 0.1f' in serial
    assert 'num_spikes = std::min(num_spikes, num_spikes_host)' in serial
    sources=[ROOT/'src/lif-omp/main.cpp',ROOT/'src/lif-cuda/main.cu',ROOT/'src/lif-cuda/reference.h']
    audit=dict(status='PASS',original_argv=[10000,32,30000],metadata_argv=[1000,1000,400],
               old_serial_argv=[256,8,32],baseline='f2eff678b',
               production='entire numerical body token-identical to original OMP and preexisting serial',
               original_reference='owned copy byte-identical to upstream CUDA, unchanged',
               source_native_predicate='original final-spike sorted-prefix min(counts), reftimeabs0.1 unchanged; stronger full state verification separate',
               source_model_notes='strict >1 after refractory scaling; dV before clamp; negative clock not reset; initialvoltageabove1 may cause singular interpolation',
               sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (LOG/'source-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    gates.append(dict(gate='complete-source-recipe-model-audit',status='PASS'))
    run('make-clean',['make','clean']); run('make-build',['make'])
    run('compile-fixtures',['g++',*FLAGS,'check/accuracy.cpp','kernels.cpp','-lm','-o',LOG/'accuracy'])
    run('source-model-analytic-fixtures',[LOG/'accuracy'])
    run('compile-actual',['g++',*FLAGS,'check/actual.cpp','-lm','-o',LOG/'actual'])
    run('compile-san-fixtures',['g++',*FLAGS,*SAN,'check/accuracy.cpp','kernels.cpp','-lm','-o',LOG/'accuracy-san'])
    run('san-fixtures',[LOG/'accuracy-san'])
    run('compile-san-driver',['g++',*FLAGS,*SAN,'main.cpp','kernels.cpp','-lm','-o',LOG/'driver-san'])
    capture('san-driver-fixture',LOG/'driver-san',['17','3','131'])
    run('cmake-configure',['cmake','-S',SRC,'-B',LOG/'cmake','-DCMAKE_BUILD_TYPE=Release'])
    run('cmake-build',['cmake','--build',LOG/'cmake','-j2'])
    c=capture('cmake-fixture',LOG/'cmake/lif-serial',['17','3','300'])
    n=capture('make-fixture',SRC/'main',['17','3','300'])
    for path in n.iterdir(): assert path.read_bytes()==(c/path.name).read_bytes(),path.name
    gates.append(dict(gate='Make-CMake-all-full-fixture-bytes-identical',status='PASS'))
    for args in [[1,1,1],[1,1,30000],[255,1,32],[256,1,32],[257,3,32],[31,7,999]]:
        capture('shape-'+'-'.join(map(str,args)),SRC/'main',list(map(str,args)))
    # Official metadata workload is distinct from the original Make standard;
    # preserve and verify it too, never label it fulloriginal10000/32/30000.
    capture('official-metadata-1000-1000-400',SRC/'main',['1000','1000','400'])
    invalid=[[],['1'],['1','2'],['1','2','3','4'],['0','1','1'],['-1','2','1'],
             ['1','0','1'],['1','-2','1'],['1','1','0'],['1','1','-1'],['nan','2','1'],
             ['1x','2','1'],['1','2','bad'],['99999999999999999999','2','1']]
    for i,args in enumerate(invalid): run('cli-negative-'+str(i),[SRC/'main',*args],1)
    run('cmake-cli-negative',[LOG/'cmake/lif-serial','0','1','1'],1)
    run('compile-faults',['g++',*FLAGS,'main.cpp','kernels.cpp','check/faults.cpp',
                        '-Wl,--wrap=malloc,--wrap=fwrite,--wrap=fclose','-lm','-o',LOG/'fault-driver'])
    for mode in [f'malloc{i}' for i in range(1,10)]+['write','close']:
        directory=Path(tempfile.mkdtemp(prefix='fault-'+mode+'-',dir=LOG))
        run('fault-'+mode,[LOG/'fault-driver','3','2','2'],1,env=dict(ENV,LIF_CAPTURE=str(directory),LIF_TEST_FAIL=mode))
    cap=capture('integrity-fixture',SRC/'main',['3','2','7'])
    run('existing-capture-guard',[SRC/'main','3','2','7'],1,env=dict(ENV,LIF_CAPTURE=str(cap)))
    run('missing-capture-dir',[SRC/'main','3','2','7'],1,env=dict(ENV,LIF_CAPTURE=str(LOG/'missing/capture')))
    run('long-capture-path',[SRC/'main','3','2','7'],1,env=dict(ENV,LIF_CAPTURE='x'*4096))
    for path in sorted(cap.iterdir()):
        original=path.read_bytes(); data=bytearray(original); data[0]^=1; path.write_bytes(data)
        run('independent-rejects-'+path.name,[LOG/'actual',cap],1); path.write_bytes(original)
    fault=serial.replace('  bool ok = true;','  bool ok = false;'); assert fault!=serial
    (LOG/'fixture-native-fail.cpp').write_text(fault)
    run('compile-native-fail',['g++',*FLAGS,'-I',SRC,LOG/'fixture-native-fail.cpp','kernels.cpp','-lm','-o',LOG/'native-fail'])
    run('nativeFAIL-nonzero',[LOG/'native-fail','3','2','2'],1)
    run('symbols',['nm','-C',SRC/'main'])
    symbols=(LOG/'symbols.log').read_text(); assert ' T test(' in symbols
    assert not re.search(r'GOMP_|omp_get_|pthread_create|cudaLaunch',symbols)
    gates.append(dict(gate='opaque-step-TU-noLTO-no-offload-symbols',status='PASS'))
    (LOG/'gates.json').write_text(json.dumps(dict(status='PASS',count=len(gates),gates=gates),indent=2)+'\n')
    print(f'All {len(gates)} LIF prerequisites PASS; original10000/32/30000 NOT launched here')

if __name__=='__main__': main()

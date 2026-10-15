#!/usr/bin/env python3
"""Bounded lifecycle only. Never launches the original 1000-repeat run."""
import os, pathlib, subprocess, json, time, hashlib, shutil, struct
ROOT=pathlib.Path(__file__).resolve().parents[2]
SRC=ROOT/'src/addBiasQKV-serial'
P=ROOT/'.porting-state/porting_logs/addBiasQKV-serial'
R=P/'recovery'
R.mkdir(exist_ok=True)
gates=[]
def gate(name,cmd,expected=0,env=None):
    start=time.time(); e=os.environ.copy(); e.update(env or {})
    with (R/(name+'.log')).open('wb') as f:
        p=subprocess.run([str(x) for x in cmd],cwd=ROOT,env=e,stdout=f,stderr=subprocess.STDOUT)
    elapsed=time.time()-start
    (R/(name+'.exit')).write_text(str(p.returncode)+'\n')
    gates.append(dict(name=name,command=[str(x) for x in cmd],env=env or {},exit=p.returncode,expected=expected,runtime_s=elapsed))
    (R/'gates.json').write_text(json.dumps(gates,indent=2)+'\n')
    print(name,p.returncode,'expected',expected,flush=True)
    if p.returncode!=expected: raise RuntimeError('failed gate '+name)
def audit():
    original=(ROOT/'src/addBiasQKV-cuda/main.cu').read_text()
    ref=(ROOT/'src/addBiasQKV-cuda/reference.h').read_text()
    assert (SRC/'reference.h').read_text()==ref.replace('  #pragma omp parallel for collapse(2)\n','')
    for text in ['int batch_size = 8;','int seq_len = 1024;','int hidden_units = 768;','int head_num = 12;','int repeat = 1000;','std::mt19937 rng(123);','const float input_scale  = 0.5f;','const float output_scale = 1.25f;']:
        assert text in original,text
    make=(SRC/'Makefile').read_text(); k=(SRC/'kernel.cpp').read_text();main=(SRC/'main.cpp').read_text()
    assert './$(program)\n' in make and '-fno-lto' in make
    assert 'for(int block=0;block<m;++block)' in k and 'for(int j=0;j<4;++j)' in k
    assert 'addBiasQKV_reference' not in k
    for token in ['template<','#pragma omp','__atomic','_mm_','std::thread','thread_local']:
        assert token not in k+main,token
    assert main.count('i<repeat;++i) kernel(')==2
    assert 'Apache License, Version 2.0' in (SRC/'LICENSE').read_text()
    receipt={'baseline':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
             'original_files':{str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in (ROOT/'src/addBiasQKV-cuda').iterdir() if x.is_file()},
             'sourceCPU':'Original reference.h exactly minus OpenMP pragma; distinct production geometry and independent LD lattice oracle',
             'GPU_execution':'unavailable; no hardware parity or performance claim'}
    (R/'source-audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('source audit PASS',flush=True)
if __name__=='__main__':
 audit()
 free=shutil.disk_usage(P).free
 assert free>int(5.5*1024**3)+150_000_000,'PRNA reserve/headroom preflight'
 (R/'preflight.json').write_text(json.dumps({'free_bytes':free,'PRNA_exclusive':int(3.5*1024**3),'headroom':2*1024**3,'full_capture_expected':113255520,'owned_limit':200000000},indent=2))
 gate('make-build',['make','-C',SRC])
 cxx=['g++','-std=c++17','-O3','-fno-tree-vectorize','-fno-tree-slp-vectorize','-fno-lto','-ffp-contract=off']
 gate('accuracy-build',cxx+[SRC/'accuracy.cpp',SRC/'kernel.cpp','-o',R/'accuracy'])
 gate('math-fixtures',[R/'accuracy'])
 gate('fullshape-one-source-math',[R/'accuracy','--full'])
 native=SRC/'main'; bounded=['2','7','48','3','2']
 gate('make-bounded',[native]+bounded,env={'ADDBIAS_CAPTURE':str(R/'bounded.bin')})
 gate('bounded-source-math',[R/'accuracy',R/'bounded.bin'])
 gate('cmake-configure',['cmake','-S',SRC,'-B',R/'cmake','-DCMAKE_BUILD_TYPE=Release'])
 gate('cmake-build',['cmake','--build',R/'cmake','--target','addBiasQKV-serial','addBiasQKV-accuracy','-j2'])
 gate('cmake-native',[R/'cmake/addBiasQKV-serial']+bounded,env={'ADDBIAS_CAPTURE':str(R/'cmake.bin')})
 gate('cmake-math',[R/'cmake/addBiasQKV-accuracy',R/'cmake.bin'])
 assert (R/'bounded.bin').read_bytes()==(R/'cmake.bin').read_bytes()
 gate('parent-configure',['cmake','-S',P/'parent','-B',R/'parent','-DCMAKE_BUILD_TYPE=Release'])
 gate('parent-build',['cmake','--build',R/'parent','--target','addBiasQKV-serial','-j2'])
 gate('parent-native',[R/'parent/owned/addBiasQKV-serial']+bounded,env={'ADDBIAS_CAPTURE':str(R/'parent.bin')})
 assert (R/'bounded.bin').read_bytes()==(R/'parent.bin').read_bytes()
 san=['g++','-std=c++17','-O1','-g','-fno-omit-frame-pointer','-fno-pie','-no-pie','-fsanitize=address,undefined','-ffp-contract=off']
 gate('san-build',san+[SRC/'main.cpp',SRC/'kernel.cpp','-o',R/'san-main'])
 gate('san-math-build',san+[SRC/'accuracy.cpp',SRC/'kernel.cpp','-o',R/'san-accuracy'])
 se={'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
 gate('san-fixtures',[R/'san-accuracy'],env=se)
 gate('san-native',[R/'san-main']+bounded,env={**se,'ADDBIAS_CAPTURE':str(R/'san.bin')})
 gate('san-artifact',[R/'san-accuracy',R/'san.bin'],env=se)
 assert (R/'bounded.bin').read_bytes()==(R/'san.bin').read_bytes()
 for i,args in enumerate([['1'],['0','2','48','3','1'],['-1','2','48','3','1'],['x','2','48','3','1'],['1','2','49','3','1'],['1','2','48','7','1'],['1','2','48','3','0'],['2147483647','2147483647','4','1','1'],['1','2','4096','1','1'],['1','2','48','3','99999999999999999999'],['1','2','48','3','1','2']]):
    gate('cli-'+str(i),[R/'san-main']+args,1,env=se)
 for i in range(1,11):
    gate('alloc-'+str(i),[R/'san-main']+bounded,1,env={**se,'ADDBIAS_FAIL_ALLOC':str(i),'ADDBIAS_CAPTURE':str(R/'unused-allocation.bin')})
 gate('io-open',[R/'san-main']+bounded,1,env={**se,'ADDBIAS_CAPTURE':str(R/'absent/output.bin')})
 gate('io-write-close',[R/'san-main']+bounded,1,env={**se,'ADDBIAS_CAPTURE':'/dev/full'})
 raw=(R/'bounded.bin').read_bytes(); n=2*7*3*48;bias=3*48*2
 changes=[(i*8,bytes([raw[i*8]^1])) for i in range(10)]
 offsets=[80,84,88,92,96,96+n,96+n+bias,96+2*n+bias,96+2*n+2*bias,96+3*n+2*bias,96+4*n+2*bias,96+5*n+2*bias]
 changes += [(o,bytes([raw[o]^1])) for o in offsets]
 for i,(off,data) in enumerate(changes):
    q=R/('corrupt-'+str(i)+'.bin');q.write_bytes(raw[:off]+data+raw[off+1:]);gate('corrupt-'+str(i),[R/'accuracy',q],1)
 for name,data in [('short',raw[:-1]),('trailing',raw+b'x')]:
    q=R/(name+'.bin');q.write_bytes(data);gate(name,[R/'accuracy',q],1)
 gate('missing',[R/'accuracy',R/'missing.bin'],1)
 gate('scoped-diff',['git','diff','--check','--','src/addBiasQKV-serial'])
 (R/'prerequisites.exit').write_text('0\n')
 print('ALL prerequisites PASS',len(gates),flush=True)

#!/usr/bin/env python3
"""Original CLI/source-factor/residual fixtures; never launches ASIC standard."""
from pathlib import Path
import json
import math
import os
import struct
import subprocess
import sys

binary,oracle=map(lambda s:Path(s).resolve(),sys.argv[1:3])
base=Path(sys.argv[3]).resolve();base.mkdir(parents=True,exist_ok=True)
source=Path(__file__).resolve().parent
def matrix(name,n,entries):
    path=base/(name+'.mtx')
    entries=sorted(entries,key=lambda e:(e[1],e[0]))
    path.write_text('%%MatrixMarket matrix coordinate real general\n'+f'{n} {n} {len(entries)}\n'+
                    ''.join(f'{r+1} {c+1} {v:.17g}\n' for r,c,v in entries))
    return path
small=matrix('analytic2',2,[(0,0,4),(1,0,.5),(0,1,.25),(1,1,.75)])
swap=matrix('matching-pivot',2,[(1,0,2),(0,1,1),(1,1,3)])
one=matrix('one',1,[(0,0,2)])
chain=[]
for n in [33,257]:
    entries=[]
    for col in range(n):
        for row,v in [(col,4),(col-1,.125),(col+1,.25)]:
            if 0<=row<n:entries.append((row,col,v))
    chain.append(matrix('chain'+str(n),n,entries))
results=[]
for name,path,pert in [('one',one,False),('analytic2',small,False),('matching-pivot',swap,False),
                       ('chain33',chain[0],False),('chain257',chain[1],False),
                       ('perturb',small,True),('add32',source/'data/nicslu/test/add32.mtx',False)]:
    cwd=base/name;cwd.mkdir(exist_ok=True);dump=cwd/'result.bin'
    args=[str(binary),'-i',str(path)]+(['-p'] if pert else [])
    run=subprocess.run(args,cwd=cwd,env=dict(os.environ,SLU_EXPORT=str(dump)),text=True,capture_output=True)
    (cwd/'native.log').write_text(run.stdout+run.stderr)
    assert run.returncode==0,(name,run.returncode,run.stderr)
    assert 'Results passed ABFT check.' in run.stdout,(name,'native original ABFT')
    ref=subprocess.run([str(oracle),'full',str(path),str(dump)]+(['-p'] if pert else []),cwd=cwd,text=True,capture_output=True)
    (cwd/'source-math.log').write_text(ref.stdout+ref.stderr)
    assert ref.returncode==0,(name,'full factor/source/matrix residual',ref.stdout,ref.stderr)
    raw=dump.read_bytes();assert raw[:8]==b'SLUSER01'
    n,nz=struct.unpack_from('=II',raw,8);assert len(raw)==16+8*nz+4*n
    xs=[v[0] for v in struct.iter_unpack('=f',raw[16+8*nz:])]
    printed=(cwd/'x.dat').read_text().split()
    assert len(printed)==n and all(math.isfinite(v) for v in xs)
    assert printed==[format(float(v),'.6g') for v in xs],(name,'original six-significant-digit output fields')
    if name=='one':assert xs==[.5]
    if name=='matching-pivot':assert xs==[-1,1]
    if name=='analytic2':
        exact=[.5/2.875,3.5/2.875]
        assert all(abs(a-b)<1e-6 for a,b in zip(xs,exact))
    results.append({'fixture':name,'status':'PASS','n':n,'factors':nz,'full_source_factor_bits_exact':True,
                    'independent_residual':not pert,'standard':False})
negative=[]
def bad(name,args):
    run=subprocess.run([str(binary),*map(str,args)],cwd=base,text=True,capture_output=True)
    (base/('negative-'+name+'.log')).write_text(run.stdout+run.stderr)
    assert run.returncode in (1,255),(name,run.returncode,run.stderr)
    assert 'AddressSanitizer' not in run.stderr and 'runtime error:' not in run.stderr,(name,run.stderr)
    negative.append(name)
for name,args in [('argc0',[]),('missing-i-value',['-p','-i']),('unknown',['-z','x']),
                  ('duplicate-i',['-i',small,'-i',small]),('missing-file',['-i',base/'missing'])]:bad(name,args)
bad_inputs={'empty':'','header':'2 2\n','rectangular':'2 3 1\n1 1 2\n',
 'zero':'0 0 0\n','truncated':'2 2 2\n1 1 1\n','index':'2 2 1\n3 1 1\n',
 'nan':'1 1 1\n1 1 nan\n','inf':'1 1 1\n1 1 inf\n',
 'duplicate':'1 1 2\n1 1 1\n1 1 2\n',
 'unsorted-columns':'2 2 2\n2 2 1\n1 1 1\n',
 'singular':'2 2 2\n1 1 1\n2 1 2\n',
 'extra':'1 1 1\n1 1 1\nextra\n'}
for name,text in bad_inputs.items():
    path=base/('bad-'+name+'.mtx');path.write_text(text);bad(name,['-i',path])
print(json.dumps({'status':'PASS','valid':results,'negative_guards':negative,'standard_run':False},indent=2))

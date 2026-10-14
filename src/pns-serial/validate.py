#!/usr/bin/env python3
"""Native CLI/source-output tests. Artifacts stay in supplied private log dir."""
from pathlib import Path
import json
import math
import os
import re
import struct
import subprocess
import sys

binary,oracle=map(lambda s:Path(s).resolve(),sys.argv[1:3])
base=Path(sys.argv[3]).resolve();base.mkdir(parents=True,exist_ok=True)
cases=[(2,1,1),(2,313,3),(4,1000,7),(22,100000,128),(24,312,5),
       (32,313,3),(64,1000,4),(22,1,154703)]
if '--metadata' in sys.argv:cases.append((5000,100,100))
results=[]
def numeric(text):
    return [line for line in text.splitlines() if line.startswith(('petri ','mean_vars:','mean_maxs:'))]
for n,s,t in cases:
    name=f'{n}-{s}-{t}'
    native=base/(name+'-native.bin');source=base/(name+'-source.bin')
    env=dict(os.environ,PNS_RESULTS=str(native))
    run=subprocess.run([str(binary),str(n),str(s),str(t)],env=env,text=True,capture_output=True)
    (base/(name+'-native.log')).write_text(run.stdout+run.stderr)
    assert run.returncode==0,(name,run.returncode,run.stderr)
    ref=subprocess.run([str(oracle),'native',str(n),str(s),str(t),str(source)],text=True,capture_output=True)
    (base/(name+'-source.log')).write_text(ref.stdout+ref.stderr)
    assert ref.returncode==0,(name,ref.returncode,ref.stderr)
    assert numeric(run.stdout)==numeric(ref.stdout),(name,'source formatted output')
    data=native.read_bytes();expected=source.read_bytes()
    assert len(data)==8*t and data==expected,(name,'all pertrajectory raw FP32/int32 source rewards')
    assert all(math.isfinite(x[0]) for x in struct.iter_unpack('=f',data[:4*t]))
    assert all(0<=x[0]<=255 for x in struct.iter_unpack('=i',data[4*t:]))
    results.append({'args':[n,s,t],'status':'PASS','all_trajectory_arrays_exact':True,'formatted_statistics_exact':True})
negative=[[],['22'],['22','100'],['22','1','1','extra'],['0','1','1'],['-2','1','1'],
 ['3','1','1'],['22','0','1'],['22','1','0'],['abc','1','1'],['22x','1','1'],
 ['22','2147483647','1'],['2147483647','1','1'],['12248','1','1'],['22','1','9999999999999999999999']]
for i,args in enumerate(negative):
    r=subprocess.run([str(binary),*args],text=True,capture_output=True)
    (base/f'negative-{i}.log').write_text(r.stdout+r.stderr)
    assert r.returncode==1,('negative',args,r.returncode)
print(json.dumps({'status':'PASS','valid':results,'negative_guards':len(negative)},indent=2))

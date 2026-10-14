#!/usr/bin/env python3
"""Generated SU fixtures exercise parsing/negative guards, not standard data."""
import json
import math
from pathlib import Path
import struct
import subprocess
import sys

executable = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2]).resolve()
output.mkdir(parents=True, exist_ok=True)

def trace(cdp=1, ns=48, dt=4000, nan=False):
    header = bytearray(240)
    struct.pack_into('<i', header, 20, cdp)
    struct.pack_into('<hh', header, 114, ns, dt)
    samples = [math.sin(k*.2) for k in range(ns)]
    if nan: samples[0] = float('nan')
    return bytes(header) + struct.pack('<'+'f'*ns, *samples)

fixtures = {
    'valid': trace()+trace()+trace(2)+trace(2),
    'empty': b'', 'short_header': b'x'*239,
    'short_samples': trace()[:-1], 'zero_dt': trace(dt=0),
    'zero_ns': trace(ns=0), 'mixed_ns': trace()+trace(ns=47),
    'mixed_dt': trace()+trace(dt=2000), 'nonfinite': trace(nan=True),
}
for name, content in fixtures.items(): (output/(name+'.su')).write_bytes(content)
base = ['-c0','1.98e-7','-c1','1.77e-6','-nc','5','-aph','600','-tau','0.002','-v','2']
cases = [(name, [], name=='valid') for name in fixtures]
cases += [('valid', ['-nc','0'], False), ('valid', ['-nc','-1'], False),
          ('valid', ['-nc','2147483647'], False), ('valid', ['-aph','-1'], False),
          ('valid', ['-aph','50000'], False), ('valid', ['-tau','1000'], False),
          ('valid', ['-tau','nan'], False), ('valid', ['-c0','-1'], False),
          ('valid', ['-c1','inf'], False), ('valid', ['-nc','oops'], False),
          ('missing', [], False)]
results=[]
for name, changes, success in cases:
    args=base.copy()
    for k in range(0,len(changes),2): args[args.index(changes[k])+1]=changes[k+1]
    args+=['-i',str(output/(name+'.su'))]
    result=subprocess.run([str(executable),*args],capture_output=True,text=True,timeout=30)
    diagnostic=result.stdout+result.stderr
    expected=(result.returncode==0) if success else result.returncode==1
    clean=not any(word in diagnostic for word in ['AddressSanitizer','runtime error:','LeakSanitizer'])
    if not expected or not clean:
        print(diagnostic); raise SystemExit(f'FAIL guard {name} {changes}: exit {result.returncode}')
    results.append({'fixture':name,'changes':changes,'exit':result.returncode,'pass':True})
print(json.dumps({'status':'PASS','cases':len(results),'results':results},indent=2))

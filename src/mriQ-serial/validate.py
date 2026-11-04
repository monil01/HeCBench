#!/usr/bin/env python3
"""CLI fixtures and exact original-source full output comparisons, not standard."""
from pathlib import Path
import hashlib
import json
import math
import os
import struct
import subprocess
import sys

binary,oracle=map(lambda s:Path(s).resolve(),sys.argv[1:3])
base=Path(sys.argv[3]).resolve();base.mkdir(parents=True,exist_ok=True)
results=[]
def run_case(name,inputfile,source=True):
    out=base/(name+'.out');ref=base/(name+'-source.out')
    r=subprocess.run([str(binary),str(inputfile),str(out)],capture_output=True,text=True)
    (base/(name+'.log')).write_text(r.stdout+r.stderr)
    assert r.returncode==0,(name,r.returncode,r.stderr)
    data=out.read_bytes();nx=struct.unpack_from('<I',data)[0]
    assert len(data)==4+8*nx and all(math.isfinite(v[0]) for v in struct.iter_unpack('<f',data[4:]))
    if source:
        q=subprocess.run([str(oracle),'source',str(inputfile),str(ref)],capture_output=True,text=True)
        (base/(name+'-source.log')).write_text(q.stdout+q.stderr)
        assert q.returncode==0,(name,q.returncode,q.stderr)
        assert data==ref.read_bytes(),(name,'full source arrays not bit-exact')
    results.append({'fixture':name,'status':'PASS','pixels':nx,'source_exact_all_output':source,
                    'sha256':hashlib.sha256(data).hexdigest(),'standard':False})

for nk,nx in [(1,1),(2,2),(3,257),(255,255),(1024,257),(1026,259),(2048,257)]:
    arrays=[]
    for axis in range(3):arrays.append([((k*(7+axis*4))%29-14)*.03125 for k in range(nk)])
    for axis in range(3):arrays.append([(j%(13+axis*2)-6)*.03125 for j in range(nx)])
    arrays.append([(k%7-3)*.125 for k in range(nk)])
    arrays.append([(k%5-2)*.0625 for k in range(nk)])
    data=struct.pack('<ii',nk,nx)+b''.join(struct.pack('<'+'f'*len(a),*a) for a in arrays)
    path=base/f'{nk}-{nx}.bin';path.write_bytes(data)
    run_case(f'{nk}-{nx}',path)

if '--authentic' in sys.argv:
    source=Path(__file__).resolve().parent/'data/upstream/mri-q/datasets'
    for shape,file in [('small','32_32_32_dataset.bin'),('large','64_64_64_dataset.bin')]:
        run_case('authentic-'+shape,source/shape/'input'/file)

neg=[]
def bad(name,args):
    r=subprocess.run([str(binary),*map(str,args)],capture_output=True,text=True)
    (base/('negative-'+name+'.log')).write_text(r.stdout+r.stderr)
    assert r.returncode==1,(name,r.returncode,r.stderr)
    assert 'AddressSanitizer' not in r.stderr and 'runtime error:' not in r.stderr,(name,r.stderr)
    neg.append(name)
bad('argc0',[]);bad('argc1',['missing']);bad('argc3',['a','b','c'])
bad('missing',[base/'no-file',base/'bad.out'])
for name,payload in [('empty',b''),('shortheader',b'1234'),('zero',struct.pack('<ii',0,1)),
 ('negative',struct.pack('<ii',-1,1)),('overflow',struct.pack('<ii',2147483647,1)),
 ('truncated',struct.pack('<ii',1,1)+bytes(28)),('extra',struct.pack('<ii',1,1)+bytes(36)),
 ('nan',struct.pack('<ii',1,1)+struct.pack('<I',0x7fc00000)+bytes(28)),
 ('inf',struct.pack('<ii',1,1)+struct.pack('<I',0x7f800000)+bytes(28)),
 ('phi-overflow',struct.pack('<ii',1,1)+bytes(24)+struct.pack('<ff',3e38,3e38))]:
    f=base/('bad-'+name+'.bin');f.write_bytes(payload)
    bad(name,[f,base/'bad.out'])
bad('output-open',[base/'1-1.bin',base])
canonical=Path(__file__).resolve().parent/'data/datasets/128x128x128/input/128x128x128.bin'
bad('original-canonical-missing-phi',[canonical,base/'not-standard.out'])
print(json.dumps({'status':'PASS_FIXTURES_ONLY','valid':results,'negative_guards':neg,
                  'original_standard':'BLOCKED canonical input missing PhiR/PhiI'},indent=2))

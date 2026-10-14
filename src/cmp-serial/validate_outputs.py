#!/usr/bin/env python3
"""Independent binary-schema/finite-output and exact source comparison gate."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

original, serial = map(Path, sys.argv[1:3])
results={}
for name in ['cmp.c.su','cmp.coher.su','cmp.stack.su']:
    data=(serial/name).read_bytes()
    assert data == (original/name).read_bytes(), f'{name}: source byte mismatch'
    position=records=count=0
    while position<len(data):
        assert len(data)-position>=240, 'truncated output header'
        ns,dt=struct.unpack_from('<HH',data,position+114)
        assert ns==2502 and dt==2000, (ns,dt)
        position+=240
        samples=struct.unpack_from('<'+'f'*ns,data,position)
        assert all(math.isfinite(value) for value in samples), name
        if name=='cmp.coher.su': assert all(0<=v<=1.001 for v in samples)
        position+=4*ns; records+=1; count+=ns
    assert records==428 and count==1070856
    results[name]={'records':records,'finite_values':count,'bytes':len(data),
                   'sha256':hashlib.sha256(data).hexdigest(),'original_identical':True}
print(json.dumps({'status':'PASS','outputs':results},indent=2))

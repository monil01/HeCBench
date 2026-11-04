#!/usr/bin/env python3
"""Original upstream compare-output tolerance, no relaxation or standard claim."""
from pathlib import Path
import json
import math
import struct
import sys

ref=Path(sys.argv[1]).read_bytes();actual=Path(sys.argv[2]).read_bytes()
assert len(ref)==len(actual) and ref[:4]==actual[:4]
count=struct.unpack_from('<I',ref)[0];assert len(ref)==4+8*count
expected=[v[0] for v in struct.iter_unpack('<f',ref[4:])]
computed=[v[0] for v in struct.iter_unpack('<f',actual[4:])]
absolute=1e-4*max(map(abs,expected));worst=0
for r,c in zip(expected,computed):
    diff=abs(r-c);worst=max(worst,diff)
    assert math.isfinite(c) and (diff<=absolute or diff<.002*abs(r)),(r,c,diff,absolute)
print(json.dumps({'status':'PASS_FIXTURE_ONLY','pixels':count,'checked_values':2*count,
 'original_abstol':absolute,'original_reltol':.002,'max_abs_error':worst,
 'rule':'diff<=1e-4*maxabs(reference) OR diff<0.002*abs(reference)',
 'reference':'original README primary archive mri-q/tools/compare-output','standard':False},indent=2))

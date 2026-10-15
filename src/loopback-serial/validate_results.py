#!/usr/bin/env python3
"""Validate all original-shape results and unchanged dump formatting."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

reference, candidate = map(Path,sys.argv[1:3])
expected=reference.read_bytes()
actual=candidate.read_bytes()
assert len(actual)==len(expected)==2*1048576*4
assert actual==expected, 'Full mean/variance source-reference mismatch'
values=struct.unpack('<'+str(2*1048576)+'f',actual)
assert all(math.isfinite(v) and v>=0 for v in values)
if len(sys.argv)==4:
    rows=0
    with Path(sys.argv[3]).open() as dump:
        for line in dump:
            fields=line.split()
            if fields and fields[0].isdigit():
                assert len(fields)==3 and int(fields[0])==rows
                assert fields[1]==format(values[rows],'.3f')
                assert fields[2]==format(values[1048576+rows],'.3f')
                rows+=1
    assert rows==1048576
print(json.dumps({'status':'PASS','rows':1048576,'finite_values':len(values),
                  'byte_identical':True,'bytes':len(actual),
                  'sha256':hashlib.sha256(actual).hexdigest()},indent=2))

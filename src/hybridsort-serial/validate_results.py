#!/usr/bin/env python3
"""Exact full original-size binary comparison and streamed scalar order/finite."""
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys

expected,candidate=map(Path,sys.argv[1:3])
assert expected.stat().st_size==candidate.stat().st_size==50000000*4
digest=hashlib.sha256();count=0;previous=-math.inf;first=None
with expected.open('rb') as ref,candidate.open('rb') as actual:
    while True:
        block=actual.read(4*1048576)
        if not block:break
        assert block==ref.read(len(block)),'all50m result mismatch'
        digest.update(block);values=array('f');values.frombytes(block)
        assert values.itemsize==4
        for value in values:
            assert math.isfinite(value) and value>=previous
            previous=value
        if first is None:first=values[0]
        count+=len(values)
assert count==50000000
print(json.dumps({'status':'PASS','fp32_values':count,'bytes':count*4,'exact_match':True,
                  'first':first,'last':previous,'sha256':digest.hexdigest()},indent=2))

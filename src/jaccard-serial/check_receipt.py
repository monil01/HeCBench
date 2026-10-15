#!/usr/bin/env python3
import re
import sys
from pathlib import Path
text=Path(sys.argv[2]).read_text()
assert not re.search(r'\b(?:FAIL|ERROR)\b',text),'failure text'
if sys.argv[1]=='native':
    repeat=int(sys.argv[3]);rows=int(sys.argv[4]);cols=int(sys.argv[5])
    assert f'Number of matrix rows and cols: {rows} {cols}' in text
    assert len(re.findall(r'^Average execution time of kernels:',text,re.M))==2
    seen={}
    for mode,stage,calls in re.findall(r'^physical mode=(\d+) stage=(\d+) calls=(\d+)$',text,re.M):
        key=int(mode),int(stage)
        assert key not in seen
        seen[key]=int(calls)
    assert seen=={(mode,stage):repeat*(2 if stage==0 else 1) for mode in (0,1) for stage in range(4)},seen
    assert len(re.findall(r'^capture .* (?:written|whole-byte-identical)$',text,re.M))==14
    if len(sys.argv)>6:assert len(re.findall(r'^PASS$',text,re.M))==2
    print('NATIVE RECEIPT PASS BOTH modes ALLphysicalstagecounts=',repeat*10,'all14 actual input/state fields')
elif sys.argv[1]=='math':
    assert len(re.findall(r'^SOURCE mode=[01] ALL fill/work/intersection/sum/output bitwise PASS$',text,re.M))==2
    assert len(re.findall(r'^LD .* bad=0 abs_tol=1e-5$',text,re.M))==10
    assert re.search(r'^ALL checks=\d+ failures=0$',text,re.M)
    print('WHOLE SOURCE+INDEPENDENT MATH RECEIPT PASS, allfields BOTHmodes, unchanged absolute1e-5')
else:raise AssertionError('native or math required')

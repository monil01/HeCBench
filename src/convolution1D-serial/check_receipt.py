#!/usr/bin/env python3
"""Check full native sweep and observed-array coverage, not timing thresholds."""
import re
import sys
from pathlib import Path
if sys.argv[1]=='--math':
    text=Path(sys.argv[2]).read_text()
    N=int(sys.argv[3])
    assert not re.search(r'\b(?:FAIL|ERROR)\b',text),'source/math failure text'
    assert len(re.findall(r'^PASS$',text,re.M))==12,'not all12 literal typed source CPU checks passed'
    assert f'WHOLE checks={10*N+14} failures=0;' in text,'incomplete exact integer/RNG checks'
    assert len(re.findall(r'^INTEGER EXACT width=',text,re.M))==4
    print('WHOLE SOURCE+MATH RECEIPT PASS: all12 literal typed sourceCPU checks and',10*N+14,'independent assertions')
    sys.exit(0)
text=Path(sys.argv[1]).read_text()
repeat=int(sys.argv[2])
N=int(sys.argv[3])
assert not re.search(r'\b(?:FAIL|ERROR)\b',text),'native failure text'
assert len(re.findall(r'^PASS$',text,re.M))==180,'not all source CPU checks passed'
expected={(m,t,f,b) for m in (3,5,7,9) for t in (8,4,2) for f in (0,1,2) for b in (64,128,256,512,1024)}
# Explicit group order follows the durable capture format.
seen=[]
for width,n,kind,mask,family,block,calls in re.findall(r'capture field=output-m(\d+)\.u16le N=(\d+) typebytes=(\d+) mask=(\d+) family=(\d+) bs=(\d+) actualcalls=(\d+)',text):
    assert int(n)==N and int(calls)==repeat and width==mask
    seen.append(tuple(map(int,(mask,kind,family,block))))
assert len(seen)==180 and set(seen)==expected,'incomplete actual output fields'
calls=[tuple(map(int,x)) for x in re.findall(r'^physical family=(\d+) block=(\d+) calls=(\d+)$',text,re.M)]
assert len(calls)==180 and all(c==repeat for _,_,c in calls)
assert sum(c for _,_,c in calls)==180*repeat
assert len(re.findall(r'capture field=input\.u8 ',text))==12
assert len(re.findall(r'capture field=mask\.u8 ',text))==12
assert len(re.findall(r'raw-roundtrip=ALL-BITS',text))==204
print('FULL RECEIPT PASS: 180 source CPU checks + 180 whole actual output fields; actual kernel calls=',180*repeat,'N=',N)

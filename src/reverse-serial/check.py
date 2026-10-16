#!/usr/bin/env python3
"""All real invocations: independently expressed LCG/distribution/parity math."""
from pathlib import Path
import struct
import sys

raw=Path(sys.argv[1]).read_bytes()
assert len(raw)>=24
magic,iterations,length=struct.unpack_from('<3Q',raw)
assert magic==0x31564552434548 and length==256 and iterations>0
assert len(raw)==24+iterations*(16+256*4)
state=123
# GNU default_random_engine=minstd_rand0, independent modular recurrence.
span=9900
scale=2147483645//span
past=span*scale
offset=24
for invocation in range(iterations):
    while True:
        state=(state*16807)%2147483647
        draw=state-1
        if draw<past:
            count=100+draw//scale
            break
    tag,saved_count=struct.unpack_from('<2Q',raw,offset);offset+=16
    assert tag==invocation and saved_count==count,'full source RNG draw/count'
    actual=struct.unpack_from('<256i',raw,offset);offset+=1024
    expected=tuple(range(255,-1,-1)) if count%2 else tuple(range(256))
    assert actual==expected,'all actual values vs parity/involution theorem'
print(f'PASS all{iterations*256} actual values and{iterations} source RNG counts: independent modular LCG/uniform rejection + exact reverse involution')

#!/usr/bin/env python3
"""Independent whole-output byte oracle; padding is observed, never given a tolerance."""
import hashlib
import json
import mmap
from pathlib import Path
import sys

SIZES = [1,4,4,2,4,8,8,12,16,16,16,32,32]
PACKED = [1,4,4,2,4,8,8,12,12,16,16,32,32]
NAMES = ['uchar_misaligned','uchar4_misaligned','uchar4_aligned','ushort_misaligned',
         'uint_aligned','uint2_misaligned','uint2_aligned','uint3_misaligned',
         'uint3_aligned','uint4_misaligned','uint4_aligned','uint8_misaligned','uint8_aligned']

def validate(directory, memory_size=49999872):
    directory=Path(directory)
    pattern=bytes(range(1,256))+b'\0'
    expected=(pattern*((memory_size+255)//256))[:memory_size]
    receipts=[]
    for index in range(-1,13):
        path=directory/('input.bin' if index<0 else f'output-{index:02d}.bin')
        assert path.stat().st_size==memory_size, f'wrong size: {path}'
        with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as actual:
            digest=hashlib.sha256(actual).hexdigest()
            if index<0:
                assert actual[:]==expected, 'input pattern mismatch'
                payload=memory_size
                padding=0
            else:
                size,packed=SIZES[index],PACKED[index]
                limit=memory_size//size*size
                payload=limit//size*packed
                padding=limit-payload
                if size==packed:
                    assert actual[:limit]==expected[:limit], f'{NAMES[index]} payload mismatch'
                else:
                    # Check EVERY byte of each field plane, no sampling.
                    for byte in range(packed):
                        assert actual[byte:limit:size]==expected[byte:limit:size], f'field byte plane {byte}'
                assert actual[limit:]==b'\0'*(memory_size-limit), 'uncopied tail changed'
            receipts.append(dict(name=path.name,sha256=digest,bytes=memory_size,
                                 payload_bytes=payload,padding_bytes=padding))
    return dict(status='PASS',method='independent positional byte/field-plane oracle',
                captured_bytes=sum(r['bytes'] for r in receipts),memory_size=memory_size,
                full_payload_bytes_checked=sum(r['payload_bytes'] for r in receipts),
                padding_policy='source excludes uint3_aligned tail padding; raw bytes retained and hashed',
                files=receipts)

if __name__=='__main__':
    result=validate(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 49999872)
    print(json.dumps(result,indent=2))

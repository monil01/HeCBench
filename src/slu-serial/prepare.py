#!/usr/bin/env python3
"""Extract original NICSLU/data ONLY under owned ignored data/; no upstream writes.

--host-patch emits apply_patch additions for original host helpers/headers.
Original vendor code is used only for its original matching/ordering/scaling
preprocessor, not as a substitute numeric factorization.
"""
from pathlib import Path,PurePosixPath
import hashlib
import json
import sys
import tarfile

here=Path(__file__).resolve().parent
root=here.parents[1]
if '--host-patch' in sys.argv:
    print('*** Begin Patch')
    for name in ['main.cpp','preprocess.cpp','symbolic.cpp','Timer.cpp']:
        print('*** Add File: src/slu-serial/'+name)
        for line in (root/'src/slu-cuda/src'/name).read_text().splitlines():print('+'+line)
    for source in sorted((root/'src/slu-cuda/include').glob('*.h')):
        print('*** Add File: src/slu-serial/'+source.name)
        for line in source.read_text().splitlines():print('+'+line)
    print('*** End Patch');sys.exit(0)

archive=root/'src/slu-cuda/src/nicslu.tar.bz2'
data=here/'data';data.mkdir(exist_ok=True)
with tarfile.open(archive,'r:bz2') as tf:
    for member in tf.getmembers():
        parts=PurePosixPath(member.name).parts
        assert not member.name.startswith('/') and '..' not in parts
        if member.isdir():continue
        if member.issym() and member.name=='nicslu/demo/matrix' and member.linkname=='/data/glu/matrix/':
            continue # obsolete external demo link; never follow/create it
        assert member.isfile(),'unexpected archive special member'
        dest=data.joinpath(*parts);dest.parent.mkdir(parents=True,exist_ok=True)
        payload=tf.extractfile(member).read()
        if dest.exists():assert dest.read_bytes()==payload,'refuse overwrite differing original vendor source'
        else:dest.write_bytes(payload)
matrix=data/'nicslu/demo/ASIC_100k.mtx'
print(json.dumps({'source':'src/slu-cuda/src/nicslu.tar.bz2','archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
 'matrix':'data/nicslu/demo/ASIC_100k.mtx','matrix_bytes':matrix.stat().st_size,
 'matrix_sha256':hashlib.sha256(matrix.read_bytes()).hexdigest(),'substituted':False},indent=2))

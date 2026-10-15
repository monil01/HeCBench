#!/usr/bin/env python3
"""Recover only this port's exact original public DVC asset; never use dvc pull."""
import hashlib
from pathlib import Path
import sys
import tarfile
import urllib.request

root=Path(__file__).resolve().parent
archive=Path(sys.argv[1]) if len(sys.argv)>1 else root/'test.tar.gz'
url='https://hecbench-geekdude.s3.amazonaws.com/files/md5/ec/857cab873164d375049d80c26be32a'
if not archive.exists():
    with urllib.request.urlopen(url, timeout=60) as response, archive.open('wb') as out:
        while block:=response.read(1048576):
            out.write(block)
data=archive.read_bytes()
assert len(data)==5416051 and hashlib.md5(data).hexdigest()=='ec857cab873164d375049d80c26be32a'
with tarfile.open(archive,'r:gz') as tar:
    for member in tar.getmembers():
        path=Path(member.name)
        assert not path.is_absolute() and '..' not in path.parts and path.parts[0] in ('Inputs','Obstacles','check')
        assert member.isdir() or member.isfile(), 'No links/special files permitted'
        target=root/path
        if member.isdir():
            target.mkdir(exist_ok=True)
        else:
            stream=tar.extractfile(member)
            assert stream is not None
            content=stream.read()
            if target.exists():
                assert target.read_bytes()==content, f'Refusing overwrite: {target}'
            else:
                with target.open('xb') as out:
                    out.write(content)
print('AUTHENTIC DVC PASS',url,'size',len(data),'md5',hashlib.md5(data).hexdigest(),'sha256',hashlib.sha256(data).hexdigest())

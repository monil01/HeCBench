#!/usr/bin/env python3
"""Recover only standard mriQ data from its original anonymous DVC object.

No dvc command/global cache/autostage/authentication and no nonserial writes.
Checks original tracked DVC MD5/size before extracting regular dataset members
under this port's ignored data/ tree. Archive paths and member types are checked.
"""
from pathlib import Path,PurePosixPath
import hashlib
import json
import subprocess
import tarfile
import struct
import sys

base=Path(__file__).resolve().parent/'data';base.mkdir(exist_ok=True)
archive=base/'datasets.tar.bz'
url='https://hecbench-geekdude.s3.amazonaws.com/files/md5/13/dd698212ba3e46f9ec08fe6a8c6e09'
expected='13dd698212ba3e46f9ec08fe6a8c6e09'
if not archive.exists():
    subprocess.run(['curl','--fail','--location','--max-time','180','--output',str(archive),url],check=True)
raw=archive.read_bytes()
assert len(raw)==23523205 and hashlib.md5(raw).hexdigest()==expected,'original DVC size/MD5 mismatch'
members=[]
with tarfile.open(archive,'r:*') as tf:
    for member in tf.getmembers():
        parts=PurePosixPath(member.name).parts
        assert '..' not in parts and not member.name.startswith('/'),'unsafe archive path'
        if not member.isfile():continue
        if '128x128x128' not in parts:continue
        target=base.joinpath(*parts)
        assert target.resolve().is_relative_to(base.resolve())
        target.parent.mkdir(parents=True,exist_ok=True)
        payload=tf.extractfile(member).read()
        if target.exists():assert target.read_bytes()==payload,'refuse overwrite differing owned data'
        else:target.write_bytes(payload)
        members.append({'member':member.name,'size':len(payload),'sha256':hashlib.sha256(payload).hexdigest()})
record={'status':'PASS_ARCHIVE_INTEGRITY_ONLY','url':url,'tracked_pointer':'src/mriQ-cuda/datasets.tar.bz.dvc',
 'archive_md5':expected,'archive_size':len(raw),'archive_sha256':hashlib.sha256(raw).hexdigest(),
 'members':members}
canonical=base/'datasets/128x128x128/input/128x128x128.bin'
payload=canonical.read_bytes();nk,nx=struct.unpack_from('<ii',payload)
record['canonical_contract']={'numK':nk,'numX':nx,'actual_bytes':len(payload),
 'required_bytes':8+4*(5*nk+3*nx),'valid':len(payload)==8+4*(5*nk+3*nx),
 'blocker':'missing PhiR/PhiI arrays; no data fabricated'}
if '--upstream' in sys.argv:
    upstream=base/'upstream-mri-q.tgz'
    primary='https://www.cs.ucr.edu/~nael/217-f19/labs/mri-q.tgz'
    if not upstream.exists():subprocess.run(['curl','--fail','--location','--max-time','180','--output',str(upstream),primary],check=True)
    record['upstream']={'url':primary,'archive_sha256':hashlib.sha256(upstream.read_bytes()).hexdigest(),'fixtures':[]}
    with tarfile.open(upstream,'r:gz') as tf:
        canonical_member=tf.extractfile('mri-q/datasets/128x128x128/input/128x128x128.bin').read()
        assert canonical_member==payload,'upstream canonical differs; require review'
        record['upstream']['canonical_identical_to_DVC']=True
        for member in tf.getmembers():
            if not member.isfile():continue
            if member.name not in ['mri-q/datasets/small/input/32_32_32_dataset.bin',
              'mri-q/datasets/large/input/64_64_64_dataset.bin',
              'mri-q/datasets/small/output/32_32_32_dataset.out',
              'mri-q/datasets/large/output/64_64_64_dataset.out']:continue
            target=base/'upstream'/member.name
            target.parent.mkdir(parents=True,exist_ok=True)
            contents=tf.extractfile(member).read()
            if target.exists():assert target.read_bytes()==contents
            else:target.write_bytes(contents)
            record['upstream']['fixtures'].append({'member':member.name,'bytes':len(contents),
              'sha256':hashlib.sha256(contents).hexdigest(),'standard_substitute':False})
print(json.dumps(record,indent=2))

#!/usr/bin/env python3
"""Recover only this serial port's original DVC input, with immutable checks."""
import hashlib
import io
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parent
NAME = 'StringSearch_Input.txt'
SHA = 'd6e6cac809f721d161ff53e77c0630eca066ec6ff6149ffb01f9c099488d2c87'
MD5 = '57b2a3c204f0d296709d4792ef403f76'


def main():
    destination = ROOT / 'data' / NAME
    if destination.is_file():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != SHA:
            raise RuntimeError('Existing input has incorrect checksum; not overwriting')
        print('PASS original String Search input SHA256')
        return
    url = 'https://hecbench-geekdude.s3.amazonaws.com/files/md5/57/b2a3c204f0d296709d4792ef403f76'
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = response.read()
    if len(archive) != 148894 or hashlib.md5(archive).hexdigest() != MD5:
        raise RuntimeError('Original DVC archive checksum/size mismatch')
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as package:
        members = package.getmembers()
        if len(members) != 1 or members[0].name != NAME or not members[0].isfile():
            raise RuntimeError('Unexpected archive members')
        payload = package.extractfile(members[0]).read()
    if len(payload) != 707706 or hashlib.sha256(payload).hexdigest() != SHA:
        raise RuntimeError('Original payload checksum/size mismatch')
    destination.parent.mkdir(exist_ok=True)
    with destination.open('xb') as output:
        output.write(payload)
    print('PASS recovered original String Search input')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Validate the exact documented DVC archive before extracting owned data."""
import hashlib
from pathlib import Path, PurePosixPath
import tarfile

root = Path(__file__).resolve().parent
archive = root / 'frames.tar.gz'
data = archive.read_bytes()
assert len(data) == 9969564, 'Unexpected original archive size'
assert hashlib.md5(data).hexdigest() == '5d1b31908060b9e3d5b804536ae30b1a', 'DVC MD5 mismatch'
print('MD5:', hashlib.md5(data).hexdigest())
print('SHA256:', hashlib.sha256(data).hexdigest())
with tarfile.open(archive, 'r:gz') as tf:
    members = tf.getmembers()
    seen = set()
    for m in members:
        p = PurePosixPath(m.name)
        assert not p.is_absolute() and '..' not in p.parts, 'Unsafe archive path'
        assert p.parts and p.parts[0] in ('input', 'output'), 'Unexpected archive root'
        assert m.isfile() or m.isdir(), 'Links/special files forbidden'
        assert p not in seen, 'Duplicate archive path'
        seen.add(p)
        target = root.joinpath(*p.parts)
        assert not target.exists(), 'Refusing to overwrite existing extracted data'
    assert sum(m.size for m in members) < 500_000_000, 'Unexpected extracted size'
    tf.extractall(root, members=members, filter='data')
    print('Safely extracted members:',len(members))
    print('Regular files:',sum(m.isfile() for m in members))
    print('Extracted bytes:',sum(m.size for m in members))

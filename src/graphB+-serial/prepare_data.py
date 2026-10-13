#!/usr/bin/env python3
"""Fetch only the graphB+ DVC object and safely extract its regular files."""
import hashlib
import io
from pathlib import Path
import tarfile
import urllib.request

BASE = Path(__file__).resolve().parent
MD5 = "6e794be5f5af14cd6f104f3a44a7219b"
ARCHIVE = BASE / "graph.tar.gz"

def main():
    data = ARCHIVE.read_bytes() if ARCHIVE.exists() else None
    if data is None:
        for key in ("files/md5/6e/794be5f5af14cd6f104f3a44a7219b", "6e/794be5f5af14cd6f104f3a44a7219b"):
            url = "https://hecbench-geekdude.s3.amazonaws.com/" + key
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    data = response.read(29538)
                print("downloaded", url)
                break
            except Exception as exc:
                print(url, exc)
        if data is None:
            raise RuntimeError("Exact DVC dataset unavailable; no substitute generated")
    if len(data) != 29537 or hashlib.md5(data).hexdigest() != MD5:
        raise RuntimeError("DVC size/checksum mismatch")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or not (member.isdir() or member.isfile()):
                raise RuntimeError("Unsafe archive member: " + member.name)
            target = BASE / path
            if target.is_symlink() or target.resolve().parent != BASE:
                raise RuntimeError("Archive must contain only owned top-level files")
            if member.isfile() and path.name != "graph.csv":
                raise RuntimeError("Unexpected archive file: " + member.name)
        for member in members:
            if member.isfile():
                content = archive.extractfile(member).read()
                target = BASE / member.name
                if target.exists() and target.read_bytes() != content:
                    raise RuntimeError("Refusing to overwrite existing differing dataset")
                target.write_bytes(content)
                print(member.name, "sha256", hashlib.sha256(content).hexdigest(), "bytes", len(content))
    if not ARCHIVE.exists():
        ARCHIVE.write_bytes(data)
    print("DVC md5", MD5, "size", len(data))

if __name__ == "__main__":
    main()

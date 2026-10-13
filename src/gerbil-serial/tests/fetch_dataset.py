#!/usr/bin/env python3
"""Retrieve only the exact README dataset, with ENA's checksum and size."""
import hashlib
import os
from pathlib import Path
import urllib.request

URL = "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR164/ERR164407/ERR164407.fastq.gz"
MD5 = "7805f4b27ca80ffb23fa984f584f5b0d"
SIZE = 76311859


def validate(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if path.stat().st_size != SIZE or digest.hexdigest() != MD5:
        raise RuntimeError("ERR164407 size/MD5 differs from ENA record")


if __name__ == "__main__":
    destination = Path(__file__).resolve().parents[1] / "ERR164407.fastq.gz"
    if destination.exists():
        validate(destination)
    else:
        partial = destination.with_suffix(".gz.part")
        try:
            with partial.open("xb") as out, urllib.request.urlopen(URL, timeout=60) as remote:
                while block := remote.read(1 << 20):
                    out.write(block)
            validate(partial)
            os.rename(partial, destination)
        except Exception:
            # Preserve a partial download for diagnosis; never accept it as data.
            raise
    print(f"DATASET VERIFIED: bytes={SIZE} md5={MD5}; gzip is streamed, no archive extraction")

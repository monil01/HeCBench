#!/usr/bin/env python3
"""Fetch exact upstream TIFFs; verify their pinned Git blob SHA-1 values."""
import hashlib
import json
from pathlib import Path
import urllib.request

REVISION = '877fa91b5f2f8886618bb0380cb5627c5653949f'
ROOT = Path(__file__).resolve().parent

def main():
    with urllib.request.urlopen(f'https://api.github.com/repos/HPSCIL/cuSTSG/git/trees/{REVISION}?recursive=1') as f:
        tree = json.load(f)['tree']
    for item in tree:
        if item['type'] != 'blob' or not item['path'].startswith(('TestData/NDVI/', 'TestData/Reliability/')):
            continue
        path = ROOT / item['path']
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.stat().st_size != item['size']:
            url = f"https://raw.githubusercontent.com/HPSCIL/cuSTSG/{REVISION}/{item['path']}"
            with urllib.request.urlopen(url, timeout=120) as src, path.open('wb') as dst:
                while True:
                    block = src.read(1024 * 1024)
                    if not block:
                        break
                    dst.write(block)
        digest = hashlib.sha1(f"blob {item['size']}\0".encode())
        with path.open('rb') as f:
            while True:
                block = f.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
        if path.stat().st_size != item['size'] or digest.hexdigest() != item['sha']:
            raise RuntimeError(f'Upstream blob checksum mismatch: {path}')
        print(item['path'], item['size'], digest.hexdigest(), 'PASS', flush=True)

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Driver contract and final durable evidence checks (not production)."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def cli(binary):
    binary = str(Path(binary).resolve())
    for args in [[], ['1', '2'], ['0'], ['-1'], ['bad'], ['1x'],
                 ['2147483648'], ['999999999999999999999999999999999']]:
        p = subprocess.run([binary, *args], capture_output=True, text=True)
        assert p.returncode == 1, (args, p.returncode, p.stderr)
    for repeat in [1, 2, 17]:
        with tempfile.TemporaryDirectory(prefix='cli-', dir=Path(binary).parent) as tmp:
            p = subprocess.run([binary, str(repeat)], capture_output=True, text=True,
                               env=dict(os.environ, CHACHA20_EVIDENCE_DIR=tmp))
            assert p.returncode == 0, p.stderr
            assert re.fullmatch(r'Average execution time of kernels: [0-9.]+ \(us\)\nPASS\n', p.stdout), p.stdout
            counts = json.loads(Path(tmp, 'counts.json').read_text())
            assert counts['repetitions'] == repeat and counts['lanes'] == 256
            assert Path(tmp, 'cipher.bin').read_bytes() == Path(tmp, 'expected.bin').read_bytes()
            print('valid repeat', repeat, counts)
    with tempfile.TemporaryDirectory(prefix='bad-evidence-', dir=Path(binary).parent) as tmp:
        p = subprocess.run([binary, '1'], capture_output=True, text=True,
                           env=dict(os.environ, CHACHA20_EVIDENCE_DIR=tmp+'/missing'))
        assert p.returncode == 3, (p.returncode, p.stderr)
    print('CLI PASS: 8 rejected invalid/overflow args, valid1/2/17, missing evidence fails3')


def standard(directory):
    d = Path(directory)
    assert (d/'standard.exit').read_text().strip() == '0'
    assert (d/'source-math.exit').read_text().strip() == '0'
    assert 'FULL PASS:' in (d/'standard-validation.log').read_text()
    assert './main 100000\n' in (d/'standard.log').read_text()
    assert '\nPASS\n' in (d/'standard.log').read_text()
    counts = json.loads((d/'counts.json').read_text())
    assert counts == dict(repetitions=100000, teams=1, lanes=256, key_bytes=32,
                          nonce_bytes=8, counter_bits=64, rounds=20,
                          bytes_per_repeat=256, position=64), counts
    original = Path('src/chacha20-omp/main.cpp').read_text()
    for literal, artifact in [('key','key.bin'), ('nonce','nonce.bin'), ('keystream','expected.bin')]:
        match = re.search(r'const char \*'+literal+r' = "([0-9a-f]+)";', original)
        assert match and bytes.fromhex(match.group(1)) == (d/artifact).read_bytes()
    files = {}
    for name, size in [('key.bin',32), ('nonce.bin',8), ('expected.bin',256),
                       ('cipher.bin',256), ('state.bin',64), ('last-block.bin',64)]:
        data=(d/name).read_bytes()
        assert len(data)==size
        files[name]=dict(bytes=size,sha256=hashlib.sha256(data).hexdigest())
    print(json.dumps(dict(status='PASS', tolerance=0, counts=counts, files=files), indent=2))


if __name__ == '__main__':
    if sys.argv[1] == 'cli':
        cli(sys.argv[2])
    elif sys.argv[1] == 'standard':
        standard(sys.argv[2])
    else:
        raise SystemExit('check.py cli BINARY | standard DIRECTORY')

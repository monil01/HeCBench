#!/usr/bin/env python3
"""CLI/output contract and durable canonical evidence schema checks (test only)."""
import array
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def cli(binary, printed=False):
    binary = str(Path(binary).resolve())
    rejected = [[], ['1'], ['1', '1'], ['1', '1', '1', '1'],
                ['0', '1', '1'], ['1', '-1', '1'], ['1', '1', '0'],
                ['x', '2', '1'], ['1x', '2', '1'], ['999999999999999999999', '2', '1'],
                ['2147483647', '2', '1'], ['1', '2', '1'],
                ['1000', '126', '125'], ['125', '2', '149']]
    for args in rejected:
        p = subprocess.run([binary, *args], capture_output=True, text=True)
        assert p.returncode == 1, (args, p.returncode, p.stderr)
    shapes = [(1, 1, 1), (125, 2, 1), (250, 2, 124), (1000, 2, 149),
              (251, 12, 5), (17, 251, 124), (1000, 201, 100)]
    for cols, rows, height in shapes:
        with tempfile.TemporaryDirectory(prefix='cli-', dir=Path(binary).parent) as d:
            env = dict(os.environ, PATHFINDER_EVIDENCE_DIR=d)
            p = subprocess.run([binary, str(cols), str(rows), str(height)],
                               capture_output=True, text=True, env=env)
            assert p.returncode == 0, (cols, rows, height, p.stderr)
            counts = json.loads(Path(d, 'counts.json').read_text())
            expected_launches = (rows - 2) // height + 1 if rows > 1 else 0
            assert counts['completed_launches'] == expected_launches
            wall = array.array('i', Path(d, 'wall.bin').read_bytes())
            final = array.array('i', Path(d, 'final.bin').read_bytes())
            assert len(wall) == cols * rows and len(final) == cols
            prior = list(wall[:cols])
            for r in range(1, rows):
                prior = [wall[r * cols + c] + min(prior[max(0, c-1):min(cols, c+2)])
                         for c in range(cols)]
            assert list(final) == prior, (cols, rows, height)
            lines = p.stdout.splitlines()
            timing = [x for x in lines if x.startswith(('Total kernel execution time:', 'Device offloading time ='))]
            assert len(timing) == 2
            if printed:
                numeric = [[int(x) for x in line.split()] for line in lines if line not in timing]
                assert numeric == [list(wall[r*cols:(r+1)*cols]) for r in range(rows)] + [list(wall[:cols]), prior]
            else:
                assert len(lines) == 2, lines
    print(f'CLI PASS: {len(rejected)} rejected unsafe/malformed, {len(shapes)} actual driver shapes exact independent row-DP; BENCH_PRINT={printed}')


def standard(directory):
    d = Path(directory)
    assert (d / 'standard.exit').read_text().strip() == '0'
    text = (d / 'standard-validation.log').read_text()
    assert 'FULL PASS: wall100000000 RNG9 exact;' in text
    counts = json.loads((d / 'counts.json').read_text())
    assert counts == dict(cols=100000, rows=1000, pyramid_height=5, teams_per_launch=400000,
                          lanes=250, completed_launches=200, row_steps=999, seed=9,
                          snapshot_rows=[5, 10, 505, 995, 999], safe_debug=True), counts
    results = {}
    for name, size in [('wall.bin', 400000000), ('final.bin', 400000),
                       ('snapshots.bin', 2000000), ('debug.bin', 65536)]:
        path = d / name
        assert path.stat().st_size == size
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1048576), b''):
                h.update(block)
        results[name] = dict(bytes=size, sha256=h.hexdigest())
    print(json.dumps(dict(status='PASS', exact_integer_tolerance=0, counts=counts, files=results), indent=2))


if __name__ == '__main__':
    if sys.argv[1] == 'cli':
        cli(sys.argv[2], '--printed' in sys.argv[3:])
    elif sys.argv[1] == 'standard':
        standard(sys.argv[2])
    else:
        raise SystemExit('check.py cli BINARY [--printed] | standard EVIDENCE_DIR')

#!/usr/bin/env python3
"""Focused host gates. Artifacts stay in the caller's owned private log dir.

Does not run the original 1000 standard; that is a separately frozen one-shot.
Every failing subprocess is retained before this harness raises an error.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import shutil

src = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
events = []

def run(name, args, expected=0, env=None, cwd=src):
    with (out / (name + '.log')).open('wb') as f:
        p = subprocess.run([str(a) for a in args], cwd=cwd,
                           env=dict(os.environ, **(env or {})), stdout=f, stderr=subprocess.STDOUT)
    (out / (name + '.exit')).write_text(str(p.returncode) + '\n')
    events.append(dict(name=name, command=[str(a) for a in args], exit=p.returncode, expected=expected))
    (out / 'gate-events.json').write_text(json.dumps(events, indent=2) + '\n')
    if p.returncode != expected:
        raise RuntimeError(f'{name}: actual {p.returncode}, expected {expected}; see {out / (name + ".log")}')

flags = ['g++', '-std=c++17', '-Wall', '-ffp-contract=off', '-fno-tree-vectorize', '-fno-tree-slp-vectorize']
run('make-clean', ['make', 'clean'])
run('make-build', ['make', 'main', 'accuracy'])
run('fixtures', ['./accuracy', '--fixtures'])
for i, args in enumerate([[], ['0'], ['-1'], [''], ['abc'], ['1x'], ['+1'], [' 1'], ['2147483648'], ['999999999999999999999999999999'], ['1','2']]):
    run(f'cli-{i}', ['./main', *args], expected=1)
for i in range(13):
    run(f'kernel-guard-{i}', ['./accuracy', '--guard', str(i)], expected=1)

sanflags = ['-O1', '-g', '-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie', '-no-pie']
san = {'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1', 'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}
run('san-build', flags + sanflags + ['main.cpp', 'kernel.cpp', '-o', out/'main-san'])
run('san-accuracy-build', flags + sanflags + ['-I.', 'check/accuracy.cpp', 'kernel.cpp', '-o', out/'accuracy-san'])
run('san-fixtures', [out/'accuracy-san', '--fixtures'], env=san)
states = out/'san-state'
states.mkdir(exist_ok=True)
run('san-native', [out/'main-san', '2'], env=dict(san, PHMM_STATE_DIR=str(states)))
run('san-validation', [out/'accuracy-san', states, '2'], env=san)

run('fault-build', flags + sanflags + ['main.cpp', 'kernel.cpp', 'check/faults.cpp',
    '-Wl,--wrap=malloc,--wrap=calloc,--wrap=fwrite,--wrap=fclose', '-o', out/'main-fault'])
for i in range(1,7):
    run(f'alloc-{i}', [out/'main-fault', '1'], expected=1,
        env=dict(san, PHMM_FAIL_ALLOCATION=str(i)))
for label, path in [('missing', out/'no-such-dir'), ('toolong', 'a'*4095)]:
    run('io-'+label, [out/'main-san', '1'], expected=1, env=dict(san, PHMM_STATE_DIR=str(path)))
for label in ['WRITE', 'CLOSE']:
    run('io-'+label.lower(), [out/'main-fault', '1'], expected=1,
        env=dict(san, PHMM_STATE_DIR=str(states), **{'PHMM_FAIL_'+label: '1'}))
full = out/'full-device'
full.mkdir(exist_ok=True)
for phase in [0,1]:
    link = full/f'state-{phase}.bin'
    if not link.is_symlink():
        link.symlink_to('/dev/full')
run('io-full-device', [out/'main-san', '1'], expected=1, env=dict(san, PHMM_STATE_DIR=str(full)))

run('cmake-configure', ['cmake', '-S', src, '-B', out/'cmake', '-DCMAKE_BUILD_TYPE=Release'])
run('cmake-build', ['cmake', '--build', out/'cmake', '-j1'])
run('cmake-ctest', ['ctest', '--test-dir', out/'cmake', '--output-on-failure'])
cmstates=out/'cmake-state'
cmstates.mkdir(exist_ok=True)
run('cmake-native', [out/'cmake/main', '3'], env={'PHMM_STATE_DIR':str(cmstates)})
run('cmake-validation', [out/'cmake/accuracy', cmstates, '3'])
# Negative verifier fixtures: schema, RNG, computed A, computed B, truncation,
# trailing data. These are copied evidence files, never production inputs.
for name, phase, offset in [('schema', 1, 0), ('rng', 0, 40),
                            ('computed-a', 1, 40+((1*41+2)*8)*8),
                            ('computed-b', 1, 40+3936*8+((1*41+1)*8)*8),
                            ('truncated', 1, None), ('trailing', 1, None)]:
    bad = out/('bad-'+name)
    bad.mkdir(exist_ok=True)
    for state in [0,1]:
        shutil.copyfile(cmstates/f'state-{state}.bin', bad/f'state-{state}.bin')
    path = bad/f'state-{phase}.bin'
    data = bytearray(path.read_bytes())
    if name == 'truncated': data = data[:-1]
    elif name == 'trailing': data += b'X'
    else: data[offset] ^= 1
    path.write_bytes(data)
    run('reject-'+name, [out/'cmake/accuracy', bad, '3'], expected=1)
print(json.dumps(dict(status='PASS', gates=len(events), original_standard_not_launched=True)))

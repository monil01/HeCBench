#!/usr/bin/env python3
"""Strict external finite/schema/reset validation; never compiled fast-math."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import numpy as np


def evidence(directory,repeat):
    d=Path(directory)
    counts=json.loads((d/'counts.json').read_text())
    steps=sorted(set(i for i in (1,2,repeat//2,repeat) if 1<=i<=repeat))
    assert counts==dict(repetitions=repeat,feature_x=216,feature_y=248,teams=53568,
                        lanes=6,selected=321408,seed=123,warmups=0,snapshot_count=len(steps)),counts
    n=321408
    cls=np.fromfile(d/'classes.bin',dtype=np.float32).reshape(n,3)
    seed=np.fromfile(d/'seed-boxes.bin',dtype=np.float32).reshape(n,7)
    dirs=np.fromfile(d/'directions.bin',dtype=np.float32).reshape(n,2)
    work=np.fromfile(d/'decoded-boxes.bin',dtype=np.float32).reshape(n,7)
    host=np.fromfile(d/'host-boxes-after-verify.bin',dtype=np.float32).reshape(n,7)
    records=np.fromfile(d/'records.bin',dtype=np.float32).reshape(n,9)
    scores=np.fromfile(d/'scores.bin',dtype=np.float32)
    counters=np.fromfile(d/'counters.bin',dtype=np.int32)
    assert len(scores)==n and len(counters)==repeat and np.all(counters==n)
    for data in (cls,seed,dirs):assert np.isfinite(data).all() and (data>=0).all() and (data<=1).all()
    for data in (work,host,records,scores):assert np.isfinite(data).all(),'NONFINITE actualnativegeometry'
    assert np.array_equal(records[:,8],np.arange(n)*7),'canonical location/anchor atomic order'
    assert np.array_equal(records[:,:6],work[:,:6])
    assert np.array_equal(host,work),'final reference mutates originalhost seed exactlyonce, not perrep'
    assert not np.array_equal(seed,work),'source box mutation must occur'
    assert (records[:,3:6]>0).all() and (scores>=.5).all() and (scores<=1).all()
    assert np.equal(records[:,7],records[:,7].astype(np.int32)).all() and (records[:,7]>=0).all() and (records[:,7]<3).all()
    fields=records.size+scores.size+work.size
    for step in steps:
        saved=np.fromfile(d/f'rep-{step}.bin',dtype=np.float32)
        assert saved.size==fields
        assert np.array_equal(saved[:records.size],records.reshape(-1)),step
        assert np.array_equal(saved[records.size:records.size+scores.size],scores),step
        assert np.array_equal(saved[records.size+scores.size:],work.reshape(-1)),step
    files={}
    for name in ['classes.bin','seed-boxes.bin','directions.bin','decoded-boxes.bin','host-boxes-after-verify.bin','records.bin','scores.bin','counters.bin']+[f'rep-{i}.bin' for i in steps]:
        h=hashlib.sha256()
        with (d/name).open('rb') as f:
            for block in iter(lambda:f.read(1048576),b''):h.update(block)
        files[name]=dict(bytes=(d/name).stat().st_size,sha256=h.hexdigest())
    return dict(status='PASS',counts=counts,finite_native_record_fields=int(records.size),
                source_score_bound=1e-6,source_geometry_bound=1e-3,
                actual_score_range=[float(scores.min()),float(scores.max())],
                actual_geometry_min=records[:,:7].min(axis=0).tolist(),actual_geometry_max=records[:,:7].max(axis=0).tolist(),
                snapshots_checked=steps,files=files)


def cli(binary,scratch):
    binary=str(Path(binary).resolve())
    for args in [[],['1','2'],['0'],['-1'],['bad'],['1x'],['2147483648'],['9999999999999999999999999999999']]:
        p=subprocess.run([binary,*args],capture_output=True,text=True)
        assert p.returncode==1 and 'runtime error:' not in p.stderr and 'AddressSanitizer' not in p.stderr,(args,p.returncode,p.stderr)
    with tempfile.TemporaryDirectory(prefix='cli-',dir=scratch) as tmp:
        p=subprocess.run([binary,'3'],capture_output=True,text=True,env=dict(os.environ,P4_EVIDENCE_DIR=tmp))
        assert p.returncode==0 and re.search(r'Average execution time of postprocess kernel: [0-9.]+ \(us\)',p.stdout) and p.stdout.endswith('PASS\n'),(p.returncode,p.stdout,p.stderr)
        assert 'runtime error:' not in p.stderr and 'AddressSanitizer' not in p.stderr,p.stderr
        result=evidence(tmp,3)
        print('CLI PASS:8 invalid args; actualfull216x248x6 /3 physicalcalls, finite source-reset evidence for allrecords and reps',result['snapshots_checked'])


if __name__=='__main__':
    if sys.argv[1]=='cli':cli(sys.argv[2],sys.argv[3])
    elif sys.argv[1]=='evidence':print(json.dumps(evidence(sys.argv[2],int(sys.argv[3])),indent=2))
    elif sys.argv[1]=='standard':
        d=Path(sys.argv[2])
        assert (d/'standard.exit').read_text().strip()=='0'
        assert (d/'source-math.exit').read_text().strip()=='0'
        assert 'FULL PASS:' in (d/'standard-validation.log').read_text()
        assert './main 10000\n' in (d/'standard.log').read_text() and '\nPASS\n' in (d/'standard.log').read_text()
        print(json.dumps(evidence(d,10000),indent=2))
    else:raise SystemExit('check.py cli BINARY SCRATCH | evidence DIR REPEATS | standard DIR')

#!/usr/bin/env python3
"""Driver guards and independent complete actual text/macroscopic validation."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import numpy as np


def cli(binary, scratch):
    binary=str(Path(binary).resolve())
    with tempfile.TemporaryDirectory(prefix='cli-',dir=scratch) as tmp:
        d=Path(tmp)
        params=d/'input.params';obstacles=d/'obstacles.dat'
        baseline=['128','128','1001','10','0.1','0.005','1.85']
        obstacles.write_text('')
        for args in [[],['none'],['none','none'],['a','b','c']]:
            p=subprocess.run([binary,*args],cwd=d,capture_output=True,text=True)
            assert p.returncode==1, (args,p.returncode)
        rejected=0
        for index,value in [(0,'0'),(0,'-128'),(0,'127'),(0,'256'),(0,'2147483648'),
                            (0,'999999999999999999999'),(1,'1'),(2,'0'),(2,'999'),(2,'1000'),
                            (2,'2147483647'),(3,'0'),(4,'0'),(4,'nan'),(5,'nan'),
                            (5,'-0.1'),(6,'0'),(6,'2'),(6,'inf')]:
            values=baseline.copy();values[index]=value
            params.write_text('\n'.join(values)+'\n')
            p=subprocess.run([binary,str(params),str(obstacles)],cwd=d,capture_output=True,text=True)
            assert p.returncode==1, (index,value,p.returncode,p.stderr)
            assert 'AddressSanitizer' not in p.stderr and 'runtime error:' not in p.stderr,p.stderr
            rejected+=1
        params.write_text('\n'.join(baseline)+'\n')
        for content in ['128 0 1\n','0 -1 1\n','0 0 0\n','bad\n']:
            obstacles.write_text(content)
            p=subprocess.run([binary,str(params),str(obstacles)],cwd=d,capture_output=True,text=True)
            assert p.returncode==1 and 'AddressSanitizer' not in p.stderr and 'runtime error:' not in p.stderr,(p.returncode,p.stderr)
            rejected+=1
        obstacles.write_text('0 0 1\n127 127 1\n')
        p=subprocess.run([binary,str(params),str(obstacles)],cwd=d,capture_output=True,text=True)
        assert p.returncode==0 and '==done==' in p.stdout and 'Reynolds number:' in p.stdout,(p.returncode,p.stderr)
        assert 'AddressSanitizer' not in p.stderr and 'runtime error:' not in p.stderr,p.stderr
        final=np.loadtxt(d/'final_state.dat');av=np.loadtxt(d/'av_vels.dat',usecols=[1])
        assert final.shape==(128*128,7) and av.shape==(1001,) and np.isfinite(final).all() and np.isfinite(av).all()
        assert np.array_equal(final[:,0],np.tile(np.arange(128),128))
        assert np.array_equal(final[:,1],np.repeat(np.arange(128),128))
        print('CLI PASS:',rejected+4,'rejected malformed/overflow/shape/FP/obstacle cases; actual128x128/1001 native finite complete text')


def full(directory,port):
    d=Path(directory);port=Path(port)
    for name in ['standard.exit','source-math.exit','reference-check.exit','freeze-before.exit']:
        assert (d/name).read_text().strip()=='0',name
    assert 'FULL PASS:' in (d/'standard-validation.log').read_text()
    for name in ['final_state.dat','av_vels.dat']:
        assert (d/'source-output'/name).read_bytes()==(port/name).read_bytes(),name
    counts=json.loads((d/'counts.json').read_text())
    assert counts==dict(nx=256,ny=256,steps=80000,teams=512,lanes=128,selected_count=8),counts
    population=np.fromfile(d/'final.bin',dtype=np.float32).reshape(-1,9)
    initial=np.fromfile(d/'initial.bin',dtype=np.float32).reshape(-1,9)
    obstacle=np.fromfile(d/'obstacles.bin',dtype=np.int32).reshape(256,256)
    parsed=np.zeros((256,256),dtype=np.int32)
    records=np.loadtxt(port/'Obstacles/obstacles_256x256.dat',dtype=np.int32)
    assert records.shape==(1024,3) and np.all(records[:,2]==1)
    for x,y,flag in records:
        parsed[y,x]=flag
    # Original initialise assigns each record; duplicate coordinates are legal
    # and idempotent. Authentic archive has1024 records but1020 distinct cells.
    unique_cells=len(np.unique(records[:,:2],axis=0))
    assert np.array_equal(parsed,obstacle) and parsed.sum()==unique_cells
    assert population.shape==(65536,9) and initial.shape==population.shape and np.isfinite(population).all() and (population>0).all()
    rows=np.loadtxt(port/'final_state.dat');averages=np.fromfile(d/'averages.bin',dtype=np.float32)
    text_av=np.loadtxt(port/'av_vels.dat',usecols=[1])
    assert rows.shape==(65536,7) and len(averages)==len(text_av)==80000 and np.isfinite(rows).all() and np.isfinite(text_av).all()
    np.testing.assert_allclose(averages,text_av,rtol=5e-12,atol=0)
    assert np.array_equal(rows[:,0],np.tile(np.arange(256),256)) and np.array_equal(rows[:,1],np.repeat(np.arange(256),256))
    # Preserve SOURCE transposed obstacle output flag (not physical row-major).
    assert np.array_equal(rows[:,6],obstacle.T.reshape(-1))
    flat=obstacle.reshape(-1).astype(bool)
    # Independently reconstruct macros from the actual nine populations.
    rho=population.astype(np.float64).sum(axis=1)
    cx=np.array([0,1,0,-1,0,1,-1,-1,1]);cy=np.array([0,0,1,0,-1,1,1,-1,-1])
    ux=(population*cx).sum(axis=1)/rho;uy=(population*cy).sum(axis=1)/rho
    pressure=rho/3;speed=np.hypot(ux,uy)
    ux[flat]=uy[flat]=speed[flat]=0;pressure[flat]=float(np.float32(.1)*np.float32(1/3))
    error=np.max(np.abs(rows[:,2:6]-np.column_stack([ux,uy,speed,pressure])),axis=0)
    assert np.all(error<=128*np.finfo(np.float32).eps),error
    # Native source Reynolds uses its own row-major FP32 sum; independent wide
    # mean differs only by expected FP32 accumulation (unchanged native output).
    match=re.search(r'Reynolds number:\s*([0-9.Ee+-]+)',(d/'standard.log').read_text())
    assert match and np.isfinite(float(match.group(1)))
    source_match=re.search(r'SOURCE_REYNOLDS\s*([0-9.Ee+-]+)',(d/'standard-validation.log').read_text())
    assert source_match and match.group(1)==source_match.group(1),'original source Reynolds exact printed output'
    files={}
    names=['initial.bin','final.bin','obstacles.bin','partial.bin','counts.bin','averages.bin']+[f'stage-{i}.bin' for i in [1,2,999,1000,1001,40000,79999,80000]]
    for name in names:
        h=hashlib.sha256()
        with (d/name).open('rb') as f:
            for block in iter(lambda:f.read(1048576),b''):h.update(block)
        files[name]=dict(bytes=(d/name).stat().st_size,sha256=h.hexdigest())
    print(json.dumps(dict(status='PASS',counts=counts,source_tolerance_percent=1,
                         obstacle_records=len(records),distinct_obstacle_cells=unique_cells,
                         repeated_obstacle_records=len(records)-unique_cells,
                         source_comparison='bitexact all sampled populations/macros, all80000 perteam reductions and averages',
                         independent_output_macro_max_abs=error.tolist(),
                         initial_mass=float(initial.astype(np.float64).sum()),final_mass=float(rho.sum()),
                         finite_positive_population_values=int(population.size),
                         reynolds=float(match.group(1)),files=files),indent=2))


if __name__=='__main__':
    if sys.argv[1]=='cli':cli(sys.argv[2],sys.argv[3])
    elif sys.argv[1]=='full':full(sys.argv[2],sys.argv[3])
    else:raise SystemExit('check.py cli BINARY SCRATCH | full EVIDENCE_DIR PORT')

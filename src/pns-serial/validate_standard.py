#!/usr/bin/env python3
"""Validate completed ORIGINAL output; never launches a simulation.

Usage: validate_standard.py standard-results.bin standard.log
Requires all million FP32 rewards and int32 maxima; reconstructs every original
host FP32 sum/product in its original order, independently of production code.
The source FP32 variance-of-variance is cancellation-sensitive; do not widen,
clamp, or substitute an exact-real moment in the accepted output.
"""
from pathlib import Path
import hashlib
import json
import math
import re
import struct
import sys

raw=Path(sys.argv[1]).read_bytes();text=Path(sys.argv[2]).read_text()
params=(22,100000,1000000)
fixture=len(sys.argv)==7 and sys.argv[3]=='--fixture'
if fixture:params=tuple(map(int,sys.argv[4:7]))
else:assert len(sys.argv)==3,'validator CLI'
n,steps,count=params
assert f'petri N={n} S={steps} T={count}' in text,'wrong native parameters'
assert len(raw)==8*count,'incomplete original trajectory arrays'
vars=[x[0] for x in struct.iter_unpack('=f',raw[:count*4])]
maxs=[x[0] for x in struct.iter_unpack('=i',raw[count*4:])]
assert all(math.isfinite(x) and -1<=x<=65024 for x in vars)
assert all(0<=x<=255 for x in maxs)
def fp32(x):return struct.unpack('=f',struct.pack('=f',x))[0]
s0=s1=s2=s3=0.0
for v,m in zip(vars,maxs):
    s0=fp32(s0+v);s1=fp32(s1+fp32(v*v))
    s2=fp32(s2+m);s3=fp32(s3+m*m)
mean=fp32(s0/count);meanmax=fp32(s2/count)
out=[mean,fp32(fp32(s1/count)-fp32(mean*mean)),meanmax,
     fp32(fp32(s3/count)-fp32(meanmax*meanmax))]
expected=[f'mean_vars: {out[0]:f}    var_vars: {out[1]:f}',
          f'mean_maxs: {out[2]:f}    var_maxs: {out[3]:f}']
for line in expected:assert line in text,('original FP32 host statistics mismatch',line)
print(json.dumps({'status':'PASS','original_standard':not fixture,'args':params,'trajectories':count,'raw_bytes':len(raw),
 'all_finite_and_source_bounds':True,'all_source_FP32_host_moments_exact':True,
 'source_population_statistics':out,'sha256':hashlib.sha256(raw).hexdigest()},indent=2))

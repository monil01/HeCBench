#!/usr/bin/env python3
"""Validate every captured VMC field; source equality is separate from wide math."""
import argparse
from pathlib import Path
import struct
import numpy as np

def jump(state, steps):
    # Independent affine modular exponentiation, not repeated production LCG.
    mul, add, a, c, mod = 1, 0, 26757677, 1, 1 << 31
    while steps:
        if steps & 1:
            mul, add = (a * mul) % mod, (a * add + c) % mod
        a, c = a*a % mod, (a*c+c) % mod
        steps >>= 1
    return (state.astype(np.uint64) * mul + add) % mod

def validate(path, source=None, equilibration=100000, generations=5000):
    raw=path.read_bytes()
    magic,n,ustage,width=struct.unpack_from("=4I",raw)
    stage=ustage if ustage<2**31 else ustage-2**32
    if magic!=0x564d4331 or width!=4 or n!=57344 or len(raw)!=32+48*n:
        raise ValueError(f"wrong snapshot layout {path}")
    if source is not None and raw!=source.read_bytes():
        raise ValueError(f"literal-source snapshot mismatch {path}")
    f=np.frombuffer(raw,dtype=np.float32,count=11*n,offset=16).reshape(11,n)
    rng=np.frombuffer(raw,dtype=np.uint32,count=n,offset=16+44*n)
    sums=np.frombuffer(raw,dtype=np.float32,count=4,offset=16+48*n)
    if not np.isfinite(f).all() or not np.isfinite(sums).all():
        raise ValueError(f"nonfinite fields {path}")
    seeds=np.arange(n,dtype=np.uint64)^5551212
    draws=7+(0 if stage==-1 else 7*equilibration+7*generations*stage)
    if not np.array_equal(rng,jump(seeds,draws)):
        raise ValueError(f"closed-form RNG stride mismatch {path}")
    q=f[:6].astype(np.longdouble)
    r1=np.sqrt(np.sum(q[:3]**2,axis=0))
    r2=np.sqrt(np.sum(q[3:]**2,axis=0))
    r12=np.sqrt(np.sum((q[:3]-q[3:])**2,axis=0))
    wave=(1+r12/2)*np.exp(-2*(r1+r2))
    error=np.max(np.abs(f[6]-wave))
    if error>1e-3:
        raise ValueError(f"independent wave mismatch {path}: {error}")
    stats=f[7:]
    bound=0 if stage==-1 else equilibration if stage==0 else generations
    if (stats<0).any() or (stats[3]>bound).any() or not np.equal(stats[3],np.floor(stats[3])).all():
        raise ValueError(f"invalid actual statistics {path}")
    if stage==-1 and stats.any():
        raise ValueError("initial statistics not zero")
    if stage>0:
        # Literal device reduction graph, independent wide sum of all values.
        work=stats.reshape(4,224,256).copy()
        for stride in (128,64,32,16,8,4,2,1):
            work[:,:,:stride]+=work[:,:,stride:2*stride]
        lanes=work[:,:,0].copy()
        for stride in (128,64,32,16,8,4,2,1):
            count=min(stride,224-stride)
            lanes[:,:count]+=lanes[:,stride:stride+count]
        if not np.array_equal(sums,lanes[:,0]):
            raise ValueError(f"original two-level reduction mismatch {path}")
        exact=np.sum(stats.astype(np.longdouble),axis=1)
        if np.any(np.abs(sums-exact)>1e-3*np.maximum(1,np.abs(exact))):
            raise ValueError(f"independent whole-vector sum mismatch {path}")
    return stage,sums.copy(),float(error)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("actual",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--samples",type=int,default=100)
    p.add_argument("--equilibration",type=int,default=100000)
    p.add_argument("--generations",type=int,default=5000)
    args=p.parse_args()
    sums=[]; worst=0.
    for stage in range(-1,args.samples+1):
        name=f"state-{stage:03d}.bin"
        got,total,error=validate(args.actual/name,args.source/name if args.source else None,args.equilibration,args.generations)
        if got!=stage:
            raise ValueError("wrong stage sequence")
        worst=max(worst,error)
        if stage>0: sums.append(total)
    means=np.mean(np.array(sums,dtype=np.float64)[:,:3]/(args.generations*57344),axis=0)
    # Derived normalization integral, not an altered production accuracy target:
    # integrate exp(-4u)*(u²t²/4-t⁴/12)*(1+t+t²/4), 0<t<u.
    # Z=79/16384, E[r1]=E[r2]=533/632, E[r12]=1643/1264.
    target=np.array([533/632,533/632,1643/1264])
    print(f"PASS {args.samples+2} complete snapshots/{(args.samples+2)*57344} walker states; "
          f"all RNG affine strides/finite geometry/wave/reduction fields; max wave abs={worst:.12g}; "
          f"source_bitexact={args.source is not None}")
    print(f"Stochastic mean diagnostic={means.tolist()} exact trial-distribution means={target.tolist()}; "
          "not a deterministic exact-physics accuracy assertion")

if __name__=="__main__":
    main()

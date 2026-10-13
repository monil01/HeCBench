"""Independent dense Boolean trajectory oracle for small CUDA-contract cases.

No port functions imported. Python arbitrary-precision RNG masked to uint32,
dense latent bits, and binary32 arithmetic model source float semantics.
Temporary fixtures and output stay under the specified private evidence path.
"""
import ctypes
import math
import pathlib
import struct
import subprocess
import sys

MASK = (1 << 32) - 1
def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]
libm = ctypes.CDLL('libm.so.6')
for name in ('log2f', 'expf'):
    func = getattr(libm, name)
    func.argtypes = [ctypes.c_float]
    func.restype = ctypes.c_float

def hash_value(v):
    v = ((v + 0x7ed55d16) + (v << 12)) & MASK
    v = ((v ^ 0xc761c23c) ^ (v >> 19)) & MASK
    v = ((v + 0x165667b1) + (v << 5)) & MASK
    v = ((v + 0xd3a2646c) ^ (v << 9)) & MASK
    v = ((v + 0xfd7046c5) + (v << 3)) & MASK
    return ((v ^ 0xb55a4f09) ^ (v >> 16)) & MASK

class Random:
    def __init__(self, seed):
        self.w = seed or MASK
        for _ in range(8):
            self.x = hash_value(self.w)
            self.y = hash_value(self.x)
            self.z = hash_value(self.y)
            self.w = hash_value(self.z)
        self.c = 0
    def next(self):
        self.y ^= (self.y << 5) & MASK
        self.y ^= self.y >> 7
        self.y ^= (self.y << 22) & MASK
        t = (self.z + self.w + self.c) & MASK
        self.z = self.w
        self.c = t >> 31
        self.w = t & 0x7fffffff
        self.x = (self.x + 1411392427) & MASK
        return (self.x + self.y + self.w) & MASK

def uniform(r):
    return f32(f32(r.next()) / f32(MASK))

def initialize(n, dim, seed, density):
    # Match scalar host getInitChance and CUDA's log2f depth.
    threshold = f32(math.sqrt(1 - math.pow(f32(1-density), f32(1/dim))))
    depth = int(f32(-libm.log2f(threshold) + 1)) if threshold > 0 else 16
    rows = []
    for i in range(n):
        word = (1 << dim)-1 if depth < 16 else 0
        r = Random((seed+i) & MASK)
        for _ in range(depth if depth < 16 else 0):
            word &= r.next()
        rows.append([bool(word & (1 << k)) for k in range(dim)])
    return rows

def product(a, b):
    return any(x and y for x, y in zip(a, b))

def delta(old, new, other, truths, weight):
    error = 0.0
    for b, truth in zip(other, truths):
        scale = weight if truth else 1.0
        error = f32(error + f32(scale * (product(new,b) != truth) - scale * (product(old,b) != truth)))
    return error

def update(a,b,truth,start,lines,seed,temp,weight,dim,chance,depth):
    n=len(a); padded=(n+15)//16*16
    for idx in range((min(lines,n)+15)//16*16):
        row=(start+idx)%padded
        if row>=n:
            continue
        # get_flip_mask and metro take RNG by value; each starts from the same state.
        r=Random((seed+idx)&MASK)
        if uniform(r)<chance:
            word=(1<<dim)-1
            for _ in range(depth):
                word &= r.next()
        else:
            word=1<<(r.next()%dim)
        proposal=[x ^ bool(word&(1<<k)) for k,x in enumerate(a[row])]
        e=delta(a[row],proposal,b,truth[row],weight)
        metro=Random((seed+idx)&MASK)
        if e<=0 or (temp>0 and uniform(metro)<libm.expf(f32(f32(-e/len(b))/temp))):
            a[row]=proposal

def run_reference(truth, dim, lines, iterations, runs, seed, chance, depth, ts, te, move, factor, weight, stuck_limit, threshold):
    h=len(truth); w=len(truth[0]); density=f32(f32(sum(map(sum,truth))/h)/w)
    transpose=[list(col) for col in zip(*truth)]
    seeds=Random(seed); best=None; distances=[]
    for _ in range(runs):
        init_seed=seeds.next(); rng=Random(seeds.next())
        a=initialize(h,dim,init_seed,density); b=initialize(w,dim,(init_seed+h)&MASK,density)
        current=f32(sum((weight if truth[i][j] else 1)*(product(a[i],b[j])!=truth[i][j]) for i in range(h) for j in range(w)))
        host=previous=current; stuck=0; temp=ts; wt=float(weight)
        lines=(lines+15)//16*16
        for iteration in range(1,iterations+1):
            if host<=threshold or temp<=te or stuck>=stuck_limit:
                break
            before=sum((wt if truth[i][j] else 1)*(product(a[i],b[j])!=truth[i][j]) for i in range(h) for j in range(w))
            start=(rng.next()%h)//16*16; draw_seed=(rng.next()+iteration)&MASK
            update(a,b,truth,start,lines,draw_seed,f32(temp/10),wt,dim,chance,depth)
            start=(rng.next()%w)//16*16; draw_seed=(rng.next()+iteration)&MASK
            update(b,a,transpose,start,lines,draw_seed,f32(temp/10),wt,dim,chance,depth)
            after=sum((wt if truth[i][j] else 1)*(product(a[i],b[j])!=truth[i][j]) for i in range(h) for j in range(w))
            current=f32(current+f32(after-before))
            if iteration%100==0:
                host=current; stuck=stuck+100 if host==previous else 0; previous=host
            if iteration%move==0:
                temp=f32(temp*factor)
                if wt>1: wt=f32(wt*factor)
                if wt<1: wt=1.0
        error=sum(product(a[i],b[j])!=truth[i][j] for i in range(h) for j in range(w))
        distances.append(f32(f32(error/h)/w))
        if best is None or error<best[0]:
            best=(error,a,b)
    return best,distances

def read_factor(path):
    lines=path.read_text().splitlines(); h,dim,count=map(int,lines[0].split())
    rows=[[b=='1' for b in line] for line in lines[1:]]
    assert len(rows)==h and all(len(row)==dim for row in rows) and sum(map(sum,rows))==count
    return rows

def main():
    binary=pathlib.Path(sys.argv[1]).resolve(); root=pathlib.Path(sys.argv[2]).resolve()
    cases=[('rect',5,7,20,16,200,2,0,-1,17,.98,1,10000,-1),
           ('boundary',33,19,32,17,30,2,0,-1,17,.98,1,10000,-1),
           ('onebit',17,33,1,1,20,1,0,-1,17,.98,1,10000,-1),
           ('anneal',5,7,8,16,40,2,2,-1,5,.5,3,10000,-1),
           ('stop',17,19,7,16,300,1,0,-1,17,.98,1,100,-1),
           ('empty',3,4,20,0,4,1,0,-1,17,.98,1,10000,-1),
           ('full',3,4,20,16,4,1,0,-1,17,.98,1,10000,-1),
           ('flipall',5,7,8,16,20,1,1,-1,17,.98,1,10000,-1),
           ('singleflip',17,19,7,16,40,1,0,-1,17,.98,1,10000,-1),
           ('threshold',5,7,20,16,200,1,0,-1,17,.98,1,10000,10000)]
    for name,h,w,dim,lines,it,runs,ts,te,move,factor,weight,stuck,threshold in cases:
        directory=root/name; directory.mkdir(parents=True,exist_ok=True)
        truth=[[name=='full' or (name!='empty' and (i*7+j*3)%11<4) for j in range(w)] for i in range(h)]
        coords=[(i,j) for i in range(h) for j in range(w) if truth[i][j]]
        data=directory/'fixture.in'
        data.write_text(f'{h} {w} {len(coords)}\n'+''.join(f'{i} {j}\n' for i,j in coords))
        chance=f32(1 if name=='flipall' else 0 if name=='singleflip' else .3)
        depth=0 if name=='flipall' else 2
        args=[str(binary),str(data),'-d',str(dim),'-r',str(runs),'-l',str(lines),'-i',str(it),'--seed','123',
              '--ts',str(ts),'--te',str(te),'--move',str(move),'--factor',str(factor),'-w',str(weight),
              '--stuck',str(stuck),'-e',str(threshold),'--fc',str(chance),'--fd',str(depth)]
        p=subprocess.run(args,cwd=directory,text=True,capture_output=True,check=True)
        (directory/'stdout.log').write_text(p.stdout+p.stderr)
        expected,distances=run_reference(truth,dim,lines,it,runs,123,chance,depth,f32(ts),f32(te),move,f32(factor),weight,stuck,threshold)
        actual_a=read_factor(sorted(directory.glob('*factor_A*'))[-1]); actual_b=read_factor(sorted(directory.glob('*factor_B*'))[-1])
        assert actual_a==expected[1] and actual_b==expected[2], f'{name}: factor trajectory mismatch'
        actual=list(map(float,sorted(directory.glob('*distances*'))[-1].read_text().split()))
        assert len(actual)==runs and all(abs(x-y)<=1e-3*max(1,abs(y)) for x,y in zip(actual,distances)), f'{name}: distance mismatch'
        print(f'PASS {name}: exact factors, {runs} run distances, error={expected[0]}')
    # Invalid input must fail before producing success or factors.
    for args in ([str(binary)], [str(binary),str(data),'--show','0'], [str(binary),str(data),'-d','33']):
        assert subprocess.run(args,capture_output=True).returncode!=0
    print('PASS invalid CLI rejection')

if __name__=='__main__':
    main()

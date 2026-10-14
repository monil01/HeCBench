#!/usr/bin/env python3
"""Distinct synthetic smoke and independent scalar math oracle, never standard data.

The oracle uses Python double arithmetic, math.fsum and Python's IEEE half
codec. It does not import production code or run training to obtain expected
results. Full binary output is checked for a one-user/one-item problem with
two different ratings. This makes ID maps identity, yet exercises collection,
normalization, initialization, random sampling, all epochs, rescaling and I/O.
"""
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

exe = str(Path(sys.argv[1]).resolve())
f32 = lambda x: struct.unpack("=f", struct.pack("=f", x))[0]
half = lambda x: struct.unpack("=e", struct.pack("=e", f32(x)))[0]

def advance(s):
    return (26757677 * s + 1) % 2147483648

def uniform(s):
    s = advance(s)
    return s, f32(s) / 2147483648

def reference(k, epochs, values, workers=4, alpha=.01, beta=.01, additive=0, lp=.05, lq=.05):
    average = f32(sum(values) / len(values))
    dev = f32(math.sqrt(sum(v*v for v in values)/len(values) - average**2))
    scale = max(f32(1e-4), dev)
    normalized = [f32(v * f32(1 / scale)) for v in values]
    states = [advance(5551212 ^ i) for i in range(256)]
    factors = []
    for d in range(k):
        states[d], u = uniform(states[d])
        factors.append(half(f32(u * f32(math.sqrt(1 / k)))))
    p, q = factors[:], factors[:]
    states = [advance(5551212 ^ i) for i in range(workers)]
    lp, lq = f32(f32(lp) / scale), f32(f32(lq) / scale)
    for epoch in range(epochs):
        rate = f32(f32(alpha) / (1 + f32(beta) * epoch**1.5) + f32(additive))
        for worker in range(workers):
            states[worker], u = uniform(states[worker])
            origin = int(f32(u * len(values))) % len(values)
            for j in range(128):
                error = normalized[(origin+j) % len(values)] - math.fsum(x*y for x,y in zip(p,q))
                # Independent simultaneous SGD equations in double precision.
                np = [half(x + rate*(error*y - lp*x)) for x,y in zip(p,q)]
                nq = [half(y + rate*(error*x - lq*y)) for x,y in zip(p,q)]
                p, q = np, nq
    factor = f32(math.sqrt(scale))
    return (0, 1, 1, k, f32(average/dev)), [f32(x*factor) for x in p+q]

def run(args, root):
    result = subprocess.run([exe, *map(str,args)], cwd=root, capture_output=True, text=True)
    if result.returncode:
        raise AssertionError(result.stderr + result.stdout)
    required = ["read problem called", "sgd_train called", "grid problem ...", "init model ...",
                "sgd_update_k128 ...", "scale model ...", "shuffle model ...", "save_model ...",
                "training application finished..."]
    for label in required:
        assert label in result.stdout, label
    assert result.stdout.count("time elapsed:") == 6
    return result.stdout

with tempfile.TemporaryDirectory(prefix="mf-sgd-serial-smoke-") as temp:
    root = Path(temp)
    tested = 0
    for k in (80, 128):
        for values in ([1.,3.], [2.,6.]):
            path = root / "distinct-smoke.bin"
            path.write_bytes(b"".join(struct.pack("=iif",0,0,r) for r in values))
            output = root / "result.model"
            run(["-k",k,"-t",2,"-s",3,path,output],root)
            data = output.read_bytes()
            assert len(data) == 20 + 2*k*4
            header = struct.unpack_from("=iiiif",data)
            expected_header, expected = reference(k,2,values)
            assert header == expected_header, (header,expected_header)
            actual = struct.unpack_from("="+"f"*(2*k),data,20)
            maximum = 0
            for i,(a,e) in enumerate(zip(actual,expected)):
                assert math.isfinite(a)
                error = abs(a-e)
                assert error <= 1e-3*max(1,abs(e)), (k,i,a,e,error)
                maximum = max(maximum,error)
            tested += 2*k
            print(f"independent math k={k}, ratings={values}: PASS {2*k} factors, max_abs={maximum:.9g}")

    # Defaults remain k80/t30/s12, independent of standard Netflix settings.
    text = run([path,root/"default.model"],root)
    assert "k          :80" in text and "num_iters  :30" in text and "num_workers:12" in text
    _, expected = reference(80,30,values,workers=12)
    actual = struct.unpack_from("="+"f"*160,(root/"default.model").read_bytes(),20)
    assert all(abs(a-e) <= 1e-3*max(1,abs(e)) for a,e in zip(actual,expected))
    tested += 160
    print("independent default k80/t30/s12: PASS 160 factors")

    run(["-k",128,"-t",3,"-s",4,"-l",".02,.07","-a",.003,"-b",.04,"-r",.0005,
         "-p","unused-validation-path",path,root/"options.model"],root)
    _, expected = reference(128,3,values,alpha=.003,beta=.04,additive=.0005,lp=.02,lq=.07)
    actual = struct.unpack_from("="+"f"*256,(root/"options.model").read_bytes(),20)
    assert all(abs(a-e) <= 1e-3*max(1,abs(e)) for a,e in zip(actual,expected))
    tested += 256
    print("independent asymmetric regularization/additive learning rate: PASS 256 factors")

    # Exercise multi-file input and every grid scheduling branch with sparse
    # grids and padded feature segments. These are smoke, not accuracy oracles.
    prefix = root/"shard"
    for shard in range(2):
        (root/f"shard{shard}").write_bytes(b"".join(struct.pack("=iif",u,v,float(1+(u+v)%5))
                                                  for u in range(shard,7,2) for v in range(5)))
    for grid in ([1,1,1,1], [2,3,1,1], [2,2,2,3], [8,6,1,1]):
        args = ["-k",128,"-t",2,"-s",4,"-u",grid[0],"-v",grid[1],"-x",grid[2],"-y",grid[3],prefix,root/"grid.model"]
        run(args,root)
        blob = (root/"grid.model").read_bytes()
        assert struct.unpack_from("=iiii",blob) == (0,7,5,128)
        assert len(blob) == 20 + (7+5)*128*4
        assert all(math.isfinite(x) for x in struct.unpack_from("="+"f"*((7+5)*128),blob,20))
        print(f"sharded grid {grid}: PASS")

        # Independent no-update algebraic case checks every restored user/item
        # row, padded segments, multi-grid initialization and scaling. Maps
        # below are an independent mt19937(123)/libstdc++ shuffle fixture.
        # They were generated by map_reference.cpp, which uses no port code.
        args = ["-k",128,"-t",1,"-s",4,"-a",0,"-l",0,"-u",grid[0],"-v",grid[1],
                "-x",grid[2],"-y",grid[3],prefix,root/"restore.model"]
        run(args,root)
        ratings = [float(1+(u+v)%5) for u in range(7) for v in range(5)]
        mean = sum(ratings)/len(ratings)
        scale = f32(math.sqrt(sum(r*r for r in ratings)/len(ratings)-mean**2))
        factor = f32(math.sqrt(scale))
        expected = []
        for count, grids, mapping in ((7,grid[0]*grid[2],[0,5,3,1,4,6,2]),
                                      (5,grid[1]*grid[3],[0,2,3,1,4])):
            seg = (count+grids-1)//grids
            size = seg*128
            states = [advance(5551212 ^ i) for i in range((seg//256+1)*256)]
            initialized = []
            for block in range(grids):
                for index in range(size):
                    sid = index % len(states)
                    states[sid], u = uniform(states[sid])
                    initialized.append(half(f32(u*f32(math.sqrt(1/128)))))
            for row in mapping:
                expected.extend(f32(x*factor) for x in initialized[row*128:(row+1)*128])
        actual = struct.unpack_from("="+"f"*1536,(root/"restore.model").read_bytes(),20)
        assert all(abs(a-e) <= 1e-3*max(1,abs(e)) for a,e in zip(actual,expected))
        tested += 1536
        print(f"independent ID restoration/padded initialization grid {grid}: PASS 1536 factors")

    # Expected input rejections are verified, not failed porting iterations.
    for content in (b"", b"bad", struct.pack("=iif",-1,0,1), struct.pack("=iif",0,0,float("nan"))):
        path.write_bytes(content)
        r = subprocess.run([exe,str(path),str(root/"invalid.model")],cwd=root,capture_output=True)
        assert r.returncode != 0
    print(f"PASS: {tested} independently checked factors; defaults, shards, grids, malformed input")

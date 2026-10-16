#!/usr/bin/env python3
"""Validate every captured production output; no production kernels imported."""
import array
import math
import struct
import sys


def require(ok, why):
    if not ok:
        raise ValueError(why)


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def rng():
    # Independent glibc random recurrence; srand(0) maps to seed 1.
    state = [1]
    for _ in range(1, 31):
        state.append(16807 * state[-1] % 2147483647)
    state += state[:3]
    for i in range(34, 344):
        state.append((state[i-31] + state[i-3]) & 0xffffffff)
    i = 344
    while True:
        v = (state[(i-31) % 344] + state[(i-3) % 344]) & 0xffffffff
        state[i % 344] = v
        i += 1
        yield v >> 1


def check(path):
    with open(path, 'rb') as stream:
        def words(n):
            raw = stream.read(n*8)
            require(len(raw) == n*8, 'truncated metadata')
            return struct.unpack('<'+'Q'*n, raw)

        def floats(n):
            require(n <= 10000000, 'unbounded profile')
            raw = stream.read(n*4)
            require(len(raw) == n*4, 'truncated floats')
            values = array.array('f')
            values.frombytes(raw)
            if sys.byteorder != 'little':
                values.byteswap()
            require(all(math.isfinite(v) for v in values), 'nonfinite data')
            return values

        magic, b, c, h, w, repeat, n = words(7)
        require(magic == 0x315055454348 and min(b,c,h,w,repeat) > 0
                and n == b*c*h*w, 'invalid header')
        x, dout = floats(n), floats(4*n)
        gen = rng()
        for values in (x, dout):
            for v in values:
                expected = f32(f32(f32(next(gen))/2147483648.0)*2.0-1.0)
                require(v == expected, 'input/RNG/source normalization mismatch')
        forward = []
        for bc in range(b*c):
            for oy in range(2*h):
                for ox in range(2*w):
                    forward.append(x[(bc*h + oy//2)*w + ox//2])
        backward, wide = [], []
        for i in range(n):
            bc, pixel = divmod(i, h*w)
            y, xx = divmod(pixel, w)
            base = (bc*2*h + 2*y)*2*w + 2*xx
            tile = [dout[base], dout[base+1], dout[base+2*w], dout[base+2*w+1]]
            total = 0.0
            for v in tile:
                total = f32(total+v)
            backward.append(total)
            wide.append(math.fsum(tile))
        count = 0
        for kind, blocks in ((1,(32,64,128,256,512,1024)),
                             (5,(32,64,128,256,512,1024)),
                             (2,(8,16,32)), (6,(8,16,32)),
                             (3,(32,64,128,256,512,1024)),
                             (7,(32,64,128,256,512,1024)),
                             (4,(8,16,32)), (8,(8,16,32))):
            expected = forward if kind in (1,2,5,6) else backward
            for block in blocks:
                require(words(3) == (kind,block,len(expected)), 'record shape/order')
                actual = floats(len(expected))
                require(actual == array.array('f', expected), 'source-order mismatch')
                if expected is backward:
                    require(all(abs(a-e) <= 1e-4 for a,e in zip(actual,wide)),
                            'independent mathematical adjoint sum mismatch')
                count += len(actual)
        require(not stream.read(1), 'trailing bytes')
    print(f'PASS all {count} actual outputs: source-order exact, independent nearest-neighbor/adjoint absolute 1e-4; complete source RNG')


if __name__ == '__main__':
    try:
        require(len(sys.argv) == 2, 'usage: check.py CAPTURE')
        check(sys.argv[1])
    except (ValueError, OSError, OverflowError, struct.error) as error:
        print('FAIL', error, file=sys.stderr)
        sys.exit(1)

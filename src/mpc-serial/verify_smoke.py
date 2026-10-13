"""Independent arbitrary-precision MPC oracle; synthetic edge tests only."""
import pathlib
import random
import struct
import subprocess
import sys
import tempfile

MASK = (1 << 64) - 1


def encode(values, dim):
    n = len(values)
    maps, payload = [], []
    for base in range(0, n, 1024):
        previous = 0
        for group in range(0, 1024, 64):
            bitmap = 0
            rows = []
            for r in range(64):
                t = group + r
                v = 0
                if base + t < n:
                    v = values[base + t]
                    if t >= dim:
                        v -= values[base + t - dim]
                rows.append(v & MASK)
            for b in range(64):
                plane = sum(((v >> b) & 1) * (1 << r) for r, v in enumerate(rows))
                delta = (plane - previous) & MASK
                previous = plane
                if delta:
                    bitmap |= 1 << b
                    payload.append(delta)
            if base + group < n:
                maps.append(bitmap)
    return [(n << 32) | (0x43504d00 - 1 + dim)] + maps + payload


def pack(words):
    return struct.pack('<' + 'Q' * len(words), *words)


def cuda_dim_scan(values, dim):
    # Emulate the exact shuffle/shared-memory schedule in prefixsumdimlong.
    result = values[:]
    scratch = [0] * 1024
    distance = dim
    while distance < 32:
        old = result[:]
        for t in range(1024):
            if t % 32 >= distance:
                result[t] = (old[t] + old[t - distance]) & MASK
        distance *= 2
    for t in range(1024):
        if t % 32 + dim > 31:
            scratch[(t // 32) * dim + t % dim] = result[t]
    for warp in range(dim):
        lanes = [scratch[lane * dim + warp] for lane in range(32)]
        for distance in (1, 2, 4, 8, 16):
            old = lanes[:]
            for lane in range(distance, 32):
                lanes[lane] = (old[lane] + old[lane - distance]) & MASK
        for lane in range(32):
            scratch[lane * dim + warp] = lanes[lane]
    for t in range(32, 1024):
        result[t] = (result[t] + scratch[(t // 32) * dim + t % dim - dim]) & MASK
    return result


def main():
    binary = pathlib.Path(sys.argv[1]).resolve()
    rng = random.Random(20261013)
    special = [0, 1 << 63, 0x7ff0000000000000, 0xfff0000000000000,
               0x7ff8000000001234, 0x7ff0000000000001, 1, MASK]
    cases = 0
    with tempfile.TemporaryDirectory(prefix='mpc-serial-smoke-') as directory:
        work = pathlib.Path(directory)
        raw = work / 'edge.bin'
        for dim in range(1, 33):
            for n in (1, 63, 64, 65, 1023, 1024, 1025):
                values = [rng.getrandbits(64) for _ in range(n)]
                values[:min(n, len(special))] = special[:min(n, len(special))]
                raw.write_bytes(pack(values))
                subprocess.run([str(binary), str(raw), str(dim)], cwd=work,
                               check=True, stdout=subprocess.DEVNULL)
                expected = pack(encode(values, dim))
                assert (work / 'compression.txt').read_bytes() == expected, (dim, n, 'encode')
                # Decode an independently generated stream, not just our own output.
                (work / 'oracle.bin').write_bytes(expected)
                subprocess.run([str(binary), 'oracle.bin'], cwd=work,
                               check=True, stdout=subprocess.DEVNULL)
                assert (work / 'decompression.txt').read_bytes() == pack(values), (dim, n, 'decode')
                cases += 1
        for values in ([0] * 2051, [MASK] * 2048, list(range(2049))):
            raw.write_bytes(pack(values))
            subprocess.run([str(binary), str(raw), '1'], cwd=work,
                           check=True, stdout=subprocess.DEVNULL)
            assert (work / 'compression.txt').read_bytes() == pack(encode(values, 1))
            subprocess.run([str(binary), 'compression.txt'], cwd=work,
                           check=True, stdout=subprocess.DEVNULL)
            assert (work / 'decompression.txt').read_bytes() == pack(values)
            cases += 1
        invalid = [[], ['missing.bin'], [str(raw), '0'], [str(raw), '33'],
                   [str(raw), '1x'], [str(raw), '']]
        for args in invalid:
            result = subprocess.run([str(binary), *args], cwd=work, capture_output=True)
            assert result.returncode != 0, args
        for stream in (b'x', pack([0]), pack([(1024 << 32) | 0x43504d00]),
                       pack([(1 << 32) | 0x43504d00, 1]),
                       pack([(1 << 32) | 0x43504d00, 0, 2])):
            (work / 'bad.bin').write_bytes(stream)
            result = subprocess.run([str(binary), 'bad.bin'], cwd=work, capture_output=True)
            assert result.returncode != 0
    # Verify the actual source shuffle schedule against sequential recurrence.
    for residuals in ([1] * 1024, [rng.getrandbits(64) for _ in range(1024)]):
        for dim in range(1, 33):
            intended = residuals[:]
            for t in range(dim, 1024):
                intended[t] = (intended[t] + intended[t - dim]) & MASK
            assert cuda_dim_scan(residuals, dim) == intended, dim
    print(f'Independent Python oracle PASS: {cases} exact compression/decompression cases, 11 rejected invalid inputs')
    print('CUDA dimensional scan emulation PASS: all dimensions 1..32, uniform and random residuals')


if __name__ == '__main__':
    main()

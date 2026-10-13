#!/usr/bin/env python3
"""Independent integer-set oracle; fixtures are separate from standard data."""
import hashlib
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
BINARY = Path(os.environ.get("SI_BINARY", ROOT / "main"))


def invoke(args, success=True):
    result = subprocess.run([str(BINARY), *map(str, args)],
                            capture_output=True, text=True, timeout=120)
    if success:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0, args
    return result


def check_output(path, sets, partition):
    raw = path.read_text().splitlines()
    expected_pairs = []
    p = min(partition, len(sets))
    if p:
        for a in range(0, len(sets), p):
            for b in range(a, len(sets), p):
                for i in range(a, min(a + p, len(sets))):
                    for j in range(i + 1 if a == b else b, min(b + p, len(sets))):
                        expected_pairs.append((i + 1, j + 1))
    assert len(raw) == len(sets) * (len(sets) - 1) // 2
    assert len(raw) == len(expected_pairs)
    total = 0
    for line, pair in zip(raw, expected_pairs):
        match = re.fullmatch(r"\((\d+),(\d+)\): (\S+)", line)
        assert match, line
        i, j = int(match[1]), int(match[2])
        assert (i, j) == pair
        expected = len(set(sets[i - 1]) & set(sets[j - 1]))
        assert float(match[3]) == expected, (i, j, match[3], expected)
        total += expected
    return len(raw), total


def read_dataset(path):
    blob = path.read_bytes()
    k, u, total = struct.unpack_from("=IIQ", blob)
    sizes = struct.unpack_from(f"={k}I", blob, 16)
    elements = struct.unpack_from(f"={total}I", blob, 16 + 4 * k)
    assert len(blob) == 16 + 4 * k + 4 * total
    assert sum(sizes) == total
    offset = 0
    sets = []
    for size in sizes:
        sets.append(list(elements[offset:offset + size]))
        offset += size
    return sets, u, hashlib.sha256(blob).hexdigest()


def fixture(path, sets, universe):
    # Test-generated binary input, explicitly not the standard dataset.
    data = struct.pack("=IIQ", len(sets), universe, sum(map(len, sets)))
    data += b"".join(struct.pack("=I", len(s)) for s in sets)
    data += b"".join(struct.pack("=I", e) for s in sets for e in s)
    path.write_bytes(data)


def main():
    with tempfile.TemporaryDirectory(prefix="si-oracle-", dir=ROOT) as directory:
        temp = Path(directory)
        for order in ("asc", "desc"):
            dataset = ROOT / "data" / f"out_{order}_uniform_1000_1000_100.bin"
            sets, universe, checksum = read_dataset(dataset)
            assert len(sets) == 1000 and universe == 1000
            assert all(s == sets[0] for s in sets), "original reseeding semantics"
            out = temp / f"{order}.txt"
            result = invoke(["--input", dataset, "--output", out, "--check"])
            assert "PASS: independently checked 1000000 tile entries" in result.stdout
            pairs, total = check_output(out, sets, 10000)
            assert total == pairs * len(set(sets[0]))
            print(f"standard {order}: sha256={checksum}, set-size={len(sets[0])}, "
                  f"{pairs} pairs, sum={total}; all 1000000 matrix entries checked")
        cases = [([], 0), ([[]], 0), ([[], [0, 5, 5], [5, 0], [1, 2], [2, 5], [], [5]], 5)]
        rng = random.Random(19937)
        for cardinality in (2, 3, 8, 11, 17):
            sets = [[rng.randrange(14) for _ in range(rng.randrange(20))]
                    for _ in range(cardinality)]
            cases.append((sets, 13))
        checked = 0
        for case, (sets, universe) in enumerate(cases):
            dataset = temp / f"fixture-{case}.bin"
            fixture(dataset, sets, universe)
            for partition in sorted({1, 2, 3, 4, 7, len(sets) or 1, 10000}):
                out = temp / "fixture.txt"
                result = invoke(["--input", dataset, "--partition", partition, "--output", out, "--check"])
                assert "PASS: independently checked" in result.stdout
                check_output(out, sets, partition)
                checked += 1
        print(f"oracle fixtures: {checked} runs; empty/singleton/duplicates/zero/universe endpoint/partial tiles checked")
        good = temp / "good.bin"
        fixture(good, [[1], [2]], 3)
        invoke([] , success=False)
        invoke(["--input", good, "--partition", 0], success=False)
        invoke(["--input", good, "--partition", "-1"], success=False)
        invoke(["--input", temp / "missing"], success=False)
        invoke(["--input", good, "--output", temp / "missing-dir/out"], success=False)
        for name, blob in (("truncated", good.read_bytes()[:-1]),
                           ("trailing", good.read_bytes() + b"x"),
                           ("size-mismatch", struct.pack("=IIQIIII", 2, 3, 2, 2, 2, 1, 2)),
                           ("range", struct.pack("=IIQII", 1, 3, 1, 1, 4))):
            bad = temp / name
            bad.write_bytes(blob)
            invoke(["--input", bad], success=False)
        assert invoke(["--help"]).returncode == 0
        print("invalid CLI/input/output: correctly rejected; help succeeds")
    print("PASS: all independent integer-set and analytical checks")


if __name__ == "__main__":
    main()

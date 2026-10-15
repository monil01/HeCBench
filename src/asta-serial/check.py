#!/usr/bin/env python3
"""CLI gates and full saved-standard counts/schema/hash checker."""
import csv
import hashlib
import json
import pathlib
import subprocess
import sys


def cli(binary):
    binary = str(pathlib.Path(binary).resolve())
    cases = [["-i", "0"], ["-i", "257"], ["-g", "0"], ["-r", "0"],
             ["-w", "-1"], ["-m", "0"], ["-n", "0"], ["-s", "0"],
             ["-i", "1", "-s", "5"], ["-r", "1bad"], ["-r", "2147483648"],
             ["-w", "2147483647", "-r", "1"], ["-m", "2147483647"],
             ["-n", "2147483647"], ["-g", "2147483647"], ["-z"], ["-m"],
             ["extra"], ["-d", "0"]]
    for args in cases:
        r = subprocess.run([binary, *args], capture_output=True, text=True)
        assert r.returncode == 1, (args, r.returncode, r.stdout, r.stderr)
        assert "Average kernel" not in r.stdout, args
    r = subprocess.run([binary, "-h"], capture_output=True, text=True)
    assert r.returncode == 0 and "Usage:" in r.stderr
    configurations = [
        ["-m", "1", "-n", "1", "-s", "1", "-i", "1", "-g", "5", "-w", "0", "-r", "3"],
        ["-m", "5", "-n", "19", "-s", "7", "-i", "2", "-g", "3", "-w", "2", "-r", "5"],
        ["-m", "17", "-n", "601", "-s", "32", "-i", "8", "-g", "16", "-w", "2", "-r", "3"],
        ["-m", "7", "-n", "1025", "-s", "1024", "-i", "256", "-g", "5", "-w", "1", "-r", "2"],
    ]
    for args in configurations:
        r = subprocess.run([binary, *args], capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.endswith("PASS\n"), (args, r.returncode, r.stdout, r.stderr)
    print(f"CLI PASS: {len(cases)} negative, help, 4 complete fixture workloads including fourth unroll/padding/identity")


def standard(directory):
    directory = pathlib.Path(directory)
    counts = json.loads((directory / "counts.json").read_text())
    expected = dict(A=197, B=1113, b=32, n=35588, blocks=16, threads=64,
                    warmups=10, repeats=100, completed=110, elements=7016352,
                    head=219276, fp_bytes=4, **{"pass": True})
    assert counts == expected, counts
    with (directory / "repetitions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 110
    for i, row in enumerate(rows):
        assert {k: int(v) for k, v in row.items()} == dict(
            rep=i, timed=int(i >= 10), head=219276, finished=219256, exact_source_match=1), row
    assert (directory / "standard.exit").read_text().strip() == "0"
    log = (directory / "standard.log").read_text()
    assert "./main" in log and "Average kernel execution time " in log and "PASS\n" in log and "FAIL" not in log
    math = (directory / "standard-validation.log").read_text()
    assert "FULL PASS: elements=7016352 sourceCPU_bitexact independent_inverse_index RNG5432_draws=7016352 marked=219256 fixed=5 " in math
    hashes = {}
    for name, size in [("input.bin", 28065408), ("output.bin", 28065408),
                       ("source.bin", 28065408), ("finished.bin", 877044)]:
        path = directory / name
        assert path.stat().st_size == size, (name, path.stat().st_size, size)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert hashes["output.bin"] == hashes["source.bin"]
    print(json.dumps(dict(status="PASS", counts=counts, actual_arrays_exact=True,
                         repetitions_checked=110, marked_super_elements=219256,
                         fixed_super_elements=5, sha256=hashes,
                         limits=["Legal ascending-team atomic schedule; no GPU race/performance equivalence claimed.",
                                 "OMP fourth-load typo repaired to original CUDA input load; four-unroll capacity explicitly guarded."]), indent=2))


if __name__ == "__main__":
    assert len(sys.argv) == 3 and sys.argv[1] in ("cli", "standard")
    (cli if sys.argv[1] == "cli" else standard)(sys.argv[2])

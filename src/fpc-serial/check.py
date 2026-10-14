#!/usr/bin/env python3
"""Gate orchestration and saved-standard evidence checks; never an algorithm oracle."""
import hashlib
import json
import pathlib
import re
import subprocess
import sys


def cli(binary):
    binary = str(pathlib.Path(binary).resolve())
    cases = [[], ["2"], ["0", "1"], ["-2", "1"], ["3", "1"],
             ["2", "0"], ["2", "-1"], ["2junk", "1"],
             ["2", "1junk"], ["99999999999999999999", "1"],
             ["2147483646", "1"], ["2", "2147483648"], ["2", "1", "x"]]
    for args in cases:
        result = subprocess.run([binary, *args], capture_output=True, text=True)
        assert result.returncode == 1, (args, result.returncode, result.stdout, result.stderr)
    for args in [["2", "3"], ["6", "5"], ["16", "3"], ["64", "2"]]:
        result = subprocess.run([binary, *args], capture_output=True, text=True)
        assert result.returncode == 0 and result.stdout.endswith("PASS\n"), (
            args, result.returncode, result.stdout, result.stderr)
        print("native fixture", args, result.stdout.strip().replace("\n", "; "))
    print(f"CLI PASS: {len(cases)} negative and 4 complete valid workloads")


def standard(directory):
    directory = pathlib.Path(directory)
    counts = json.loads((directory / "counts.json").read_text())
    fixed = dict(wgs=256, repeat=100, rng_draws=67108864, packed_bytes=16777216,
                 values=4194304, teams=16384, fpc_repeats=100, fpc2_repeats=100,
                 **{"pass": True})
    for key, value in fixed.items():
        assert counts[key] == value, (key, counts[key], value)
    mathlog = (directory / "standard-validation.log").read_text()
    match = re.search(r"full source/math/RNG/packing PASS: draws=(\d+) words=(\d+) "
                      r"compressed_bytes=(\d+) source=(\d+) histogram ([0-9 ]+)", mathlog)
    assert match, mathlog
    draws, words, total, source = map(int, match.groups()[:4])
    histogram = list(map(int, match.group(5).split()))
    assert draws == counts["rng_draws"] and words == counts["values"]
    assert len(histogram) == 7 and sum(histogram) == words
    assert sum(n * s for n, s in zip(histogram, [1, 1, 2, 2, 2, 1, 4])) == total
    assert total == source == counts["source_bytes"] == counts["warmup_fpc"] == counts["warmup_fpc2"]
    log = (directory / "standard.log").read_text()
    assert "timed repetitions: 100/100" in log and "PASS\n" in log and "FAIL" not in log
    assert (directory / "standard.exit").read_text().strip() == "0"
    checksums = {}
    for name, expected_size in [("input.bin", 67108864), ("values.bin", 33554432)]:
        path = directory / name
        assert path.stat().st_size == expected_size
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
        checksums[name] = checksum.hexdigest()
    result = dict(status="PASS", counts=counts, first_match_histogram=histogram,
                  classified_words_all_kernel_calls=words * 202, sha256=checksums,
                  limitations=["Original C++ input shift is undefined; audited x86 OMP "
                               "32-bit masked shift convention chosen explicitly, not universal CUDA equivalence."])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    assert len(sys.argv) == 3 and sys.argv[1] in ("cli", "standard")
    (cli if sys.argv[1] == "cli" else standard)(sys.argv[2])

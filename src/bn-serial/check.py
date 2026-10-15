#!/usr/bin/env python3
"""Negative CLI gates and durable full-original-standard schema/hashes."""
import hashlib
import json
import pathlib
import struct
import subprocess
import sys


def cli(binary):
    binary = str(pathlib.Path(binary).resolve())
    cases = [[], ["unused"], ["unused", "0"], ["unused", "-1"],
             ["unused", "1bad"], ["unused", ""], ["unused", "2147483648"],
             ["unused", "99999999999999999999999999"], ["unused", "1", "extra"],
             ["/no-such-bn-directory/output", "1"]]
    for args in cases:
        result = subprocess.run([binary, *args], capture_output=True, text=True)
        assert result.returncode != 0, (args, result.stdout, result.stderr)
        assert "Initialization" not in result.stdout, (args, result.stdout)
    print(f"CLI PASS: {len(cases)} malformed/overflow/nonpositive/output-path cases; no full workload launched")


def standard(directory):
    directory = pathlib.Path(directory)
    assert (directory / "standard.exit").read_text().strip() == "0"
    log = (directory / "standard.log").read_text()
    assert "Check genScoreKernel results: PASS" in log
    assert "Check findBestGraph results: PASS (100/100 iterations)" in log
    assert "FAIL" not in log and "./main result 10" in log
    validation = (directory / "standard-validation.log").read_text()
    assert "FULL PASS: 6749370 source-bitexact and independent FP32 local scores; 4500 node scores/parent sets; 100 complete RNG/search/acceptance/DAG iterations; top3 final graphs;" in validation
    files = {"data.bin": 108000, "LG.bin": 2408, "initial-orders.bin": 2025,
             "localscore.bin": 26997480, "source-localscore.bin": 26997480,
             "search.bin": 423400, "best-graphs.bin": 6075, "best-scores.bin": 12}
    hashes = {}
    for name, size in files.items():
        path = directory / name
        assert path.stat().st_size == size, (name, path.stat().st_size, size)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    scores = struct.unpack("=3f", (directory / "best-scores.bin").read_bytes())
    rows = (directory / "result").read_text().splitlines()
    assert len(rows) == 144, len(rows)
    graph_bytes = (directory / "best-graphs.bin").read_bytes()
    for slot, score in enumerate(scores):
        start = slot * 48
        assert rows[start] == f"score:{score:.6f}"
        assert rows[start + 1] == "Best Graph:"
        for node in range(45):
            actual = list(map(int, rows[start + 2 + node].split()))
            expected = list(graph_bytes[slot * 2025 + node * 45:slot * 2025 + (node + 1) * 45])
            assert actual == expected, (slot, node)
        assert rows[start + 47] == "-" * 68
    hashes["result"] = hashlib.sha256((directory / "result").read_bytes()).hexdigest()
    result = dict(status="PASS", native_exit=0, standard_command="./main result 10",
                  generations=10, search_iterations=100, local_scores=6749370,
                  node_score_and_parent_sets=4500, final_scores=scores, sha256=hashes,
                  limitations=["Defined log(0!) and repaired original invalid winner tags/8-bit reconstruction, parent terminators and graph decode. Literal buggy graphs are not asserted equivalent.",
                               "Independent exact source-FP32 mathematics passes; binary64 lgamma drift is reported separately, not hidden by relaxed source tolerance."])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    assert len(sys.argv) == 3 and sys.argv[1] in ("cli", "standard")
    (cli if sys.argv[1] == "cli" else standard)(sys.argv[2])

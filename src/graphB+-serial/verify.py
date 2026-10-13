#!/usr/bin/env python3
"""Run independent numeric checks; store full evidence only in private logs."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess
import time

BASE = Path(__file__).resolve().parent

def run(command, log, cwd=BASE, expect=0, raw=None):
    started = time.monotonic()
    try:
        env = os.environ.copy()
        if raw is not None:
            env["GRAPHB_RAW_COUNTS"] = str(raw)
        result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)
        log.write_text("command: " + repr(command) + "\nexit: " + str(result.returncode) +
                       "\nwall_seconds: " + str(time.monotonic() - started) + "\n" +
                       result.stdout + "\nSTDERR\n" + result.stderr)
    except FileNotFoundError as exc:
        log.write_text("command: " + repr(command) + "\nunavailable: " + str(exc) + "\n")
        return None
    if expect is not None and result.returncode != expect:
        raise RuntimeError(f"Unexpected exit {result.returncode}: {command}; see {log}")
    return result

def parse(path):
    rows = list(csv.reader(path.open()))
    if rows[0] != ["original node ID", " percentage node was in agreeable majority"]:
        raise RuntimeError("Wrong node CSV header")
    marker = ["source node ID", " destination node ID", " percentage edge was in tree", " percentage edge was negative"]
    split = rows.index(marker)
    values = {}
    for row in rows[1:split]:
        if len(row) != 2:
            raise RuntimeError("Wrong node CSV shape")
        key = ("node", int(row[0]))
        if key in values:
            raise RuntimeError("Duplicate node output")
        values[key] = [float(row[1])]
    for row in rows[split + 1:]:
        if len(row) != 4:
            raise RuntimeError("Wrong edge CSV shape")
        key = ("edge", int(row[0]), int(row[1]))
        if key in values:
            raise RuntimeError("Duplicate edge output")
        values[key] = [float(row[2]), float(row[3])]
    return values

def compare(actual, expected):
    a, b = parse(actual), parse(expected)
    if a.keys() != b.keys():
        raise RuntimeError("Node/edge IDs differ")
    count, max_abs = 0, 0.0
    for key in b:
        for got, ref in zip(a[key], b[key]):
            error = abs(got - ref)
            if not math.isfinite(got) or not math.isfinite(ref) or error > 1e-3 * max(1.0, abs(ref)):
                raise RuntimeError(f"Numerical mismatch {key}: actual={got} reference={ref}")
            count += 1
            max_abs = max(max_abs, error)
    return count, max_abs

def summaries(stdout):
    return [line.strip() for line in stdout.splitlines()
            if re.match(r"\s*(number of trees|Min depth|Max depth|Avg depth|\d+:)", line)]

def compare_raw(actual, expected):
    def records(path):
        result = {}
        for row in csv.reader(path.open()):
            width = 2 if row[0] == "node" else 3
            key = tuple(row[:width])
            if key in result:
                raise RuntimeError("Duplicate raw count key")
            result[key] = tuple(map(int, row[width:]))
        return result
    a, b = records(actual), records(expected)
    if a != b:
        raise RuntimeError("Exact raw integer counts differ")
    return sum(map(len, b.values()))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()
    logs = args.log_dir.resolve()
    logs.mkdir(parents=True, exist_ok=True)
    report = []
    run(["make", "-B", "main", "oracle", "VERIFY=yes"], logs / "verification-build.log")
    # Required standard invocation, distinct from all reduced and fixture runs.
    native = run(["make", "run", "VERIFY=yes"], logs / "standard.log", raw=logs / "standard-raw.csv")
    reference = run(["./oracle", "graph.csv", "10000", str(logs / "oracle-standard.csv")], logs / "oracle-standard.log", raw=logs / "oracle-standard-raw.csv")
    count, error = compare(BASE / "output", logs / "oracle-standard.csv")
    if summaries(native.stdout) != summaries(reference.stdout):
        raise RuntimeError("Standard depth/count stdout differs")
    rawcount = compare_raw(logs / "standard-raw.csv", logs / "oracle-standard-raw.csv")
    report.append(f"standard: 10000 trees, {count} CSV values, max_abs_error={error}, {rawcount} exact raw integer counts, exact stdout counts/depths")

    fixtures = {
        "two-node": [(10, 20, -1)],
        "zero-weight": [(10, 20, 0)],
        "chain": [(i, i + 1, -1 if i % 3 else 0) for i in range(14)],
        "cycle": [(0, 1, -1), (1, 2, -1), (2, 3, -1), (3, 0, 1), (0, 2, 0)],
        "filter-tie": [(90, 91, -1), (91, 92, 1), (5, 6, 1), (6, 7, -1), (90, 90, 1),
                       (90, 91, -1), (91, 90, 1), (1, 2, 3)],
        "wide": [(0, i, -1 if i % 3 else 1) for i in range(1, 81)] +
                [(i, i + 1, -1 if i % 2 else 0) for i in range(1, 80)] +
                [(i, i + 10, 1) for i in range(1, 70)],
    }
    cases = [("dataset-one", BASE / "graph.csv", 1), ("dataset-smoke", BASE / "graph.csv", 3),
             ("dataset-wrap", BASE / "graph.csv", 795)]
    for name, edges in fixtures.items():
        fixture = logs / (name + ".csv")
        fixture.write_text("source,target,weight\n" + "".join(f"{a},{b},{w}\n" for a, b, w in edges))
        cases += [(name + "-one", fixture, 1), (name + "-wrap", fixture, 100)]
    for name, data, iterations in cases:
        actual = logs / (name + "-actual.csv")
        expected = logs / (name + "-oracle.csv")
        native = run(["./main", str(data), str(iterations), str(actual)], logs / (name + ".log"), raw=logs / (name + "-raw.csv"))
        reference = run(["./oracle", str(data), str(iterations), str(expected)], logs / (name + "-oracle.log"), raw=logs / (name + "-oracle-raw.csv"))
        count, error = compare(actual, expected)
        if summaries(native.stdout) != summaries(reference.stdout):
            raise RuntimeError("Count/depth stdout mismatch: " + name)
        # Analytic cases also check shared preprocessing and zero sign semantics.
        values = parse(actual)
        if name.startswith("two-node"):
            if values != {("node", 10): [0.0], ("node", 20): [100.0], ("edge", 10, 20): [100.0, 100.0]}:
                raise RuntimeError("Analytic negative-edge/tied-majority case failed")
        if name.startswith("zero-weight"):
            if values != {("node", 10): [100.0], ("node", 20): [100.0], ("edge", 10, 20): [100.0, 0.0]}:
                raise RuntimeError("Analytic zero-weight case failed")
        if name.startswith("filter-tie"):
            if {key[1] for key in values if key[0] == "node"} != {90, 91, 92}:
                raise RuntimeError("Source input component tie filtering failed")
            for stat in ("skipped 1 self-edges", "skipped 1 edges with out-of-range weights",
                         "skipped 1 duplicate edges", "skipped 1 inconsistent edges"):
                if stat not in native.stdout:
                    raise RuntimeError("Missing source input filtering statistic")
        rawcount = compare_raw(logs / (name + "-raw.csv"), logs / (name + "-oracle-raw.csv"))
        report.append(f"{name}: {iterations} trees, {count} CSV values, max_abs_error={error}, {rawcount} exact raw counts, exact stdout counts/depths")
    # CLI failures must be real nonzero failures; no fake benchmark PASS line.
    for name, command in [
        ("cli-missing", ["./main"]),
        ("cli-zero", ["./main", "graph.csv", "0", str(logs / "invalid-output")]),
        ("cli-invalid", ["./main", "graph.csv", "3junk", str(logs / "invalid-output")]),
        ("cli-negative", ["./main", "graph.csv", "-1", str(logs / "invalid-output")]),
        ("missing-input", ["./main", str(logs / "nonexistent.csv"), "1", str(logs / "invalid-output")]),
        ("invalid-output", ["./main", "graph.csv", "1", str(logs / "missing-dir/out")]),
    ]:
        result = run(command, logs / (name + ".log"), expect=None)
        if result.returncode == 0:
            raise RuntimeError(name + " falsely succeeded")
        report.append(name + ": correctly rejected")
    # Read-only CUDA build attempt: bypass Makefile clean/build writes in CUDA dir.
    source = BASE.parent / "graphB+-cuda/main.cu"
    cuda = run(["nvcc", "-std=c++17", "-O3", "-arch=sm_60", "-DVERIFY", "-c", str(source),
                "-o", str(logs / "cuda-main.o")], logs / "cuda-attempt.log", expect=None)
    gpu = run(["nvidia-smi"], logs / "cuda-driver.log", expect=None)
    if cuda is None:
        report.append("CUDA cross-model: unavailable (nvcc not installed); source untouched")
    elif cuda.returncode:
        report.append("CUDA cross-model: build failed; see cuda-attempt.log")
    else:
        raise RuntimeError("CUDA became available: finish linking/running comparison before completion")
    if gpu is None:
        report.append("CUDA device diagnostic: nvidia-smi not installed; device/driver availability unverified")
    report.append("Tolerance: abs(actual-reference) <= 1e-3*max(1,abs(reference)); exact integer stdout comparison.")
    report.append("Independent computation shares only the source graph reader and std::partial_sort root selection.")
    report.append("CSV comparisons keyed by source/destination IDs because oracle leaves adjacency in original order.")
    text = "\n".join(report) + "\n"
    (logs / "accuracy.log").write_text(text)
    print(text, end="")

if __name__ == "__main__":
    main()

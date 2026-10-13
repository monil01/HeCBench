#!/usr/bin/env python3
"""Read-only focused attempt; never build or clean the CUDA sibling."""
import argparse
import hashlib
from pathlib import Path
import runpy
import sys

repo = Path(__file__).resolve().parents[2]
verifier = runpy.run_path(str(repo / "tools/verify_coverage.py"))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--serial-output", type=Path,
                    help="completed standard serial stdout log; never use smoke output")
options = parser.parse_args()
path = repo / "src/blas-fp8gemm-cuda"
binary = path / "main"
if not binary.exists():
    print("CUDA UNAVAILABLE: existing binary absent; sibling build not authorized")
    sys.exit(2)
print("CUDA binary SHA256:", hashlib.sha256(binary.read_bytes()).hexdigest())
rc, out, err = verifier["run_binary"](path, ["1"], timeout=30, model="cuda")
print(f"CUDA focused execution (standard dimensions, reduced repeats=1): exit={rc}")
print(out + err)
if rc or "API failed" in out or "FAIL" in out or out.count("-> PASS") != 6:
    print("CUDA EXECUTION UNAVAILABLE/FAILED: no successful cross-model comparison")
    sys.exit(2)
if not options.serial_output or not options.serial_output.is_file():
    print("CUDA execution passed; completed standard serial stdout is required via --serial-output.")
    print("CROSS-MODEL COMPARISON PENDING: smoke fixture has different M/N.")
    sys.exit(2)
serial = options.serial_output.read_text()
if "FAIL" in serial or serial.count("-> PASS") != 6:
    print("CROSS-MODEL COMPARISON PENDING: standard serial output is incomplete/failed")
    sys.exit(2)
# Strip make chatter and timing only. For this benchmark the deterministic
# result lines should match exactly, including shapes, expected K and errors.
def results(text):
    return [line.strip() for line in text.splitlines() if
            line.startswith("Matrix dimension") or line.startswith("Verification:")]
ok, notes = verifier["compare_outputs"]({"serial": serial, "cuda": out})
ok = ok and results(serial) == results(out)
print("CROSS-MODEL " + ("PASS" if ok else "FAIL"))
print("\n".join(notes))
sys.exit(0 if ok else 1)

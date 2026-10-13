#!/usr/bin/env python3
"""Focused read-only comparison using existing binaries and repository rules.

Never rebuild the CUDA sibling or write the shared verifier database/logs.
"""
import hashlib
from pathlib import Path
import runpy
import sys

repo = Path(__file__).resolve().parents[2]
verifier = runpy.run_path(str(repo / "tools/verify_coverage.py"))
args = ["65536", "3"]
outputs = {}
for model in ("serial", "cuda"):
    path = repo / "src" / f"mxfp4-{model}"
    binary = path / "main"
    if not binary.exists():
        print(f"{model}: UNAVAILABLE (existing binary absent; sibling build not authorized)")
        continue
    print(f"{model} binary sha256: {hashlib.sha256(binary.read_bytes()).hexdigest()}")
    rc, out, err = verifier["run_binary"](path, args, timeout=30, model=model)
    print(f"{model}: exit={rc}\n{out}{err}")
    if rc or "CUDA API failed" in out or "FAIL" in out or out.splitlines().count("PASS") != 2:
        print(f"{model}: execution unavailable/failed; NOT a passing comparison")
    else:
        outputs[model] = out
if len(outputs) != 2:
    print("CROSS-MODEL UNAVAILABLE: two successful outputs required")
    sys.exit(2)
ok, details = verifier["compare_outputs"](outputs)
print("CROSS-MODEL " + ("PASS" if ok else "FAIL"))
print("\n".join(details))
sys.exit(0 if ok else 1)

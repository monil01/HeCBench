#!/usr/bin/env python3
"""Read-only focused comparison; do not clean/build other model directories."""
import hashlib
from pathlib import Path
import runpy
import sys

repo = Path(__file__).resolve().parents[2]
verifier = runpy.run_path(str(repo / "tools/verify_coverage.py"))
args = ["128", "128", "3"]  # explicitly bounded, identical for both models
outputs = {}
for model in ("serial", "cuda"):
    path = repo / "src" / f"matrixT-{model}"
    binary = path / "main"
    if not binary.exists():
        print(f"{model}: UNAVAILABLE (existing executable absent)")
        continue
    print(f"{model} binary SHA256: {hashlib.sha256(binary.read_bytes()).hexdigest()}")
    rc, out, err = verifier["run_binary"](path, args, timeout=30, model=model)
    print(f"{model} bounded args={' '.join(args)} exit={rc}\n{out}{err}")
    if rc or "CUDA error" in out or "FAIL" in out or out.splitlines().count("PASS") != 1:
        print(f"{model}: execution unavailable/failed, NOT a passing comparison")
    else:
        outputs[model] = out
if len(outputs) != 2:
    print("CROSS-MODEL UNAVAILABLE: requires two successful outputs")
    sys.exit(2)
ok, notes = verifier["compare_outputs"](outputs)
# Also require exactly the same non-timing data, not only PASS verdicts.
serial = verifier["canonicalize"](outputs["serial"])
cuda = verifier["canonicalize"](outputs["cuda"])
ok = ok and serial["data"] == cuda["data"]
print("CROSS-MODEL " + ("PASS" if ok else "FAIL"))
print("\n".join(notes))
sys.exit(0 if ok else 1)

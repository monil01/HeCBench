#!/usr/bin/env python3
"""Read-only CUDA attempt; all input/output paths remain in the owned directory."""
from pathlib import Path
import runpy
import sys

repo = Path(__file__).resolve().parents[2]
here = Path(__file__).resolve().parent
verifier = runpy.run_path(str(repo / "tools/verify_coverage.py"))
cuda = repo / "src/bsw-cuda"
args = [str(here / "fixtures/smoke-reference.fasta"),
        str(here / "fixtures/smoke-query.fasta"), str(here / "cuda-cross-result.tsv")]
if not (cuda / "main").exists():
    print("CUDA EXECUTION UNAVAILABLE: existing bsw-cuda/main absent; sibling build not authorized")
    sys.exit(2)
rc, out, err = verifier["run_binary"](cuda, args, timeout=30, model="cuda")
print(f"CUDA bounded fixture exit={rc}\n{out}{err}")
result = here / "cuda-cross-result.tsv"
if rc or "error" in (out + err).lower() or not result.exists():
    print("CUDA EXECUTION UNAVAILABLE/FAILED; no passing comparison")
    sys.exit(2)
expected = (here / "fixtures/smoke-expected.tsv").read_bytes()
ok = result.read_bytes() == expected
print("CROSS-MODEL FIXTURE " + ("PASS" if ok else "FAIL"))
print("Bounded fixture comparison does not establish standard CUDA execution.")
sys.exit(0 if ok else 1)

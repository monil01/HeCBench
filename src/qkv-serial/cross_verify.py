"""Focused verifier using unchanged CUDA sources; artifacts stay in owned paths.

Does not rebuild/clean other workers' directories or write coverage.db.
"""
import importlib.util
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
repo = Path(__file__).resolve().parents[2]
owned = repo / ".porting-state/porting_logs/qkv-serial"
owned.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("coverage_verifier", repo / "tools/verify_coverage.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)

def run(cmd, timeout=300):
    print("$", " ".join(map(str, cmd)), flush=True)
    try:
        result = subprocess.run(cmd, env=verifier.ENV, capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        print(error)
        return None
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    print("exit=", result.returncode)
    return result

cuda = owned / "cuda-main"
build = run(["nvcc", "-std=c++17", "-O3", "-Xcompiler", "-fopenmp", "-arch=sm_120",
             str(repo / "src/qkv-cuda/main.cu"), "-lcublas", "-lcublasLt", "-o", str(cuda)], 120)
if build is None or build.returncode:
    print("GPU comparison UNAVAILABLE: CUDA build/toolchain unavailable; no passing comparison claimed.")
    sys.exit(2)
for kernel in range(1, 5):
    gpu = run([str(cuda), str(kernel)])
    if gpu is None or gpu.returncode:
        print("GPU comparison UNAVAILABLE: CUDA execution failed; no passing comparison claimed.")
        sys.exit(2)
    # The standard serial workload includes 100 large matrix products; YAML
    # provides no timeout. Allow the complete workload rather than a smoke run.
    cpu = run([str(repo / "src/qkv-serial/main"), str(kernel)], timeout=1800)
    if cpu is None or cpu.returncode:
        sys.exit(1)
    ok, notes = verifier.compare_outputs({"serial": cpu.stdout, "cuda": gpu.stdout})
    print("Canonical stdout comparison:", "MATCH" if ok else "MISMATCH", notes)
    if not ok:
        sys.exit(1)
print("All CUDA/serial self-checks and canonical stdout comparisons passed.")

"""Read-only attempt against existing CUDA binary; never build/clean its path."""
import importlib.util
import ctypes
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
repo = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("verifier",repo / "tools/verify_coverage.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)
binary = repo / "src/quantVLLM-cuda/main"
if not binary.is_file():
    print("CUDA comparison UNAVAILABLE: no existing binary; read-only attempt does not rebuild.")
    sys.exit(2)

# The CUDA benchmark ignores runtime errors and returns zero even on FAIL.
# Require an actual driver/device before treating its results as a comparison.
try:
    driver = ctypes.CDLL("libcuda.so.1")
    status = driver.cuInit(0)
    count = ctypes.c_int()
    if status or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value <= 0:
        print("CUDA comparison UNAVAILABLE: driver initialization/device query failed",status)
        sys.exit(2)
except OSError as error:
    print("CUDA comparison UNAVAILABLE:",error)
    sys.exit(2)

def run(cmd):
    print("$"," ".join(map(str,cmd)),flush=True)
    try:
        p = subprocess.run(cmd,env=verifier.ENV,capture_output=True,text=True,timeout=30)
    except (OSError,subprocess.TimeoutExpired) as error:
        print(error)
        return None
    print(p.stdout,end="")
    print(p.stderr,end="",file=sys.stderr)
    print("exit=",p.returncode)
    return p

gpu = run([str(binary),"3","33","2"])
if gpu is None or gpu.returncode:
    print("CUDA comparison UNAVAILABLE: existing binary cannot execute; no comparison passed.")
    sys.exit(2)
if gpu.stdout.splitlines().count("PASS") != 3 or "FAIL" in gpu.stdout:
    print("CUDA self-check failed; comparison not passing.")
    sys.exit(1)
cpu = run([str(repo / "src/quantVLLM-serial/main"),"3","33","2"])
if cpu is None or cpu.returncode:
    sys.exit(1)
ok,notes = verifier.compare_outputs({"cuda":gpu.stdout,"serial":cpu.stdout})
print("Canonical stdout comparison:","MATCH" if ok else "MISMATCH",notes)
print("Bounded execution only, separate from standard 4096 5137 1000 verification.")
sys.exit(0 if ok else 1)

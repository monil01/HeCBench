"""Read-only existing-CUDA attempt; never rebuild or modify other model paths."""
import ctypes
import importlib.util
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
repo = Path(__file__).resolve().parents[2]
binary = repo / "src/nbnxm-cuda/main"
if not binary.is_file():
    print("CUDA comparison UNAVAILABLE: no existing nbnxm CUDA binary; read-only attempt does not build.")
    sys.exit(2)
try:
    driver = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    code = driver.cuInit(0)
    if code or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value <= 0:
        print("CUDA comparison UNAVAILABLE: driver/device query failed",code)
        sys.exit(2)
except OSError as error:
    print("CUDA comparison UNAVAILABLE:",error)
    sys.exit(2)
spec = importlib.util.spec_from_file_location("verifier",repo / "tools/verify_coverage.py")
verifier = importlib.util.module_from_spec(spec); spec.loader.exec_module(verifier)
outputs = {}
for model,exe in [("cuda",binary),("serial",repo / "src/nbnxm-serial/main")]:
    cmd = [str(exe),"100"] # YAML standard arguments, not Makefile10000.
    print("$"," ".join(cmd),flush=True)
    try:
        p = subprocess.run(cmd,env=verifier.ENV,capture_output=True,text=True,timeout=300)
    except (OSError,subprocess.TimeoutExpired) as error:
        print(model,error); sys.exit(2 if model == "cuda" else 1)
    print(p.stdout,p.stderr,"exit=",p.returncode)
    if p.returncode: sys.exit(2 if model == "cuda" else 1)
    outputs[model] = p.stdout
ok,notes = verifier.compare_outputs(outputs)
print("Canonical stdout comparison:","MATCH" if ok else "MISMATCH",notes)
print("Timing-only output cannot establish active-force accuracy; use the independent active fixture tests.")
sys.exit(0 if ok else 1)

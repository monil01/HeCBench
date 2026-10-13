"""Attempt an existing CUDA binary without modifying its source/output directory."""
import ctypes
import importlib.util
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
repo = Path(__file__).resolve().parents[2]
owned = repo / ".porting-state/porting_logs/hungarian-serial"
owned.mkdir(parents=True,exist_ok=True)
binary = repo / "src/hungarian-cuda/main"
if not binary.is_file():
    print("CUDA comparison UNAVAILABLE: existing binary missing; no rebuild attempted.")
    sys.exit(2)
try:
    driver = ctypes.CDLL("libcuda.so.1")
    code = driver.cuInit(0)
    count = ctypes.c_int()
    if code or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value <= 0:
        print("CUDA comparison UNAVAILABLE: driver/device query failed",code)
        sys.exit(2)
except OSError as error:
    print("CUDA comparison UNAVAILABLE:",error)
    sys.exit(2)

spec = importlib.util.spec_from_file_location("verifier",repo / "tools/verify_coverage.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)
outputs = []
for model,exe in [("cuda",binary),("serial",repo / "src/hungarian-serial/main")]:
    output = owned / (model+"-cross-output.txt")
    cmd = [str(exe),str(output)]
    print("$"," ".join(cmd),flush=True)
    try:
        p = subprocess.run(cmd,cwd=owned,env=verifier.ENV,capture_output=True,text=True,timeout=300)
    except (OSError,subprocess.TimeoutExpired) as error:
        print(model,error)
        sys.exit(2 if model == "cuda" else 1)
    print(p.stdout,p.stderr,"exit=",p.returncode)
    if p.returncode:
        print("Comparison unavailable/failed: existing binary did not complete.")
        sys.exit(2 if model == "cuda" else 1)
    data = output.read_text()
    if "CUDA Runtime Error" in data:
        print("CUDA comparison UNAVAILABLE: runtime errors in redirected output.")
        sys.exit(2)
    costs = re.findall(r"Total cost is\s+(-?\d+)",data)
    if len(costs) != 10:
        print("Invalid output shape",model,costs)
        sys.exit(1)
    outputs.append(costs)
print("Exact ten-case objective comparison:","MATCH" if outputs[0] == outputs[1] else "MISMATCH")
print("GPU assignments may differ on ties; timestamps and real timings are excluded.")
sys.exit(0 if outputs[0] == outputs[1] else 1)

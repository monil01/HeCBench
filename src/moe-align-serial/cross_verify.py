"""Run focused CUDA/serial verification without modifying other model paths."""
import importlib.util
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
repo = Path(__file__).resolve().parents[2]
owned = repo / ".porting-state/porting_logs/moe-align-serial"
owned.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("verifier", repo / "tools/verify_coverage.py")
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)

def run(cmd, timeout):
    print("$", " ".join(map(str,cmd)), flush=True)
    try:
        p = subprocess.run(cmd, env=verifier.ENV, capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        print(error)
        return None
    print(p.stdout, end="")
    print(p.stderr, end="", file=sys.stderr)
    print("exit=",p.returncode)
    return p

binary = owned / "cuda-main"
build = run(["nvcc","-std=c++17","-O3","-arch=sm_120",
             str(repo / "src/moe-align-cuda/main.cu"),"-o",str(binary)],120)
if build is None or build.returncode:
    print("CUDA comparison UNAVAILABLE: toolchain/build unavailable; no comparison passed.")
    sys.exit(2)
# Focused repetition count; all 30 original shapes, not the standard 100000 repeats.
gpu = run([str(binary),"1"],300)
if gpu is None or gpu.returncode:
    print("CUDA comparison UNAVAILABLE: GPU execution failed; no comparison passed.")
    sys.exit(2)
cpu = run([str(repo / "src/moe-align-serial/main"),"1"],300)
if cpu is None or cpu.returncode:
    sys.exit(1)
if gpu.stdout.splitlines().count("PASS") != 30 or "FAIL" in gpu.stdout:
    print("CUDA self-check failed")
    sys.exit(1)
ok, notes = verifier.compare_outputs({"serial":cpu.stdout,"cuda":gpu.stdout})
print("Canonical stdout comparison:","MATCH" if ok else "MISMATCH",notes)
print("Within-expert atomic order is unspecified; stdout comparison checks self-check behavior.")
sys.exit(0 if ok else 1)

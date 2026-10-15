#!/usr/bin/env python3
"""Build-only adapter from ORIGINAL CUDA, never from production kernel bodies."""
import hashlib
import json
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parents[2]
cuda = (root / "src/zmddft-cuda/main.cu").read_text()
omp = (root / "src/zmddft-omp/main.cpp").read_text()
serial = (root / "src/zmddft-serial/main.cpp").read_text()


def statements(source):
    source = source.split("int main(")[0]
    source = source.replace("threadIdx.x", "threadIdx_x").replace("blockIdx.x", "blockIdx_x")
    return [re.sub(r"\s+", "", line.split("//")[0]) for line in source.splitlines()
            if re.match(r"\s*(?:[ast]\d+|(?:T3|T33|T63|P1|P2|Y)\[)", line)]


assert statements(cuda) == statements(omp) == statements(serial)
assert len(statements(cuda)) == 1401
table = re.search(r"D3\[512\]\s*=\s*(\{.*?\});", cuda, re.S).group(1)
for source in (omp, serial):
    other = re.search(r"d\[512\]\s*=\s*(\{.*?\});", source, re.S).group(1)
    assert re.sub(r"\s+", "", table) == re.sub(r"\s+", "", other)
generated = ["// Mechanically adapted ORIGINAL CUDA source. Test-only; do not edit.\n",
             "namespace source_cuda {\nconst double D3[512] = " + table + ";\n"]
for stage, inp, out in [(0, "X", "P1"), (1, "P1", "P2"), (2, "P2", "Y")]:
    match = re.search(r"void ker_zmddft_fwd_256x256x256_cu" + str(stage) +
                      r"\([^)]*\)\s*\{(.*?)\n\}", cuda, re.S)
    assert match
    body = match.group(1)
    shared = re.search(r"__shared__\s+double\s+(T\d+)\[2048\];", body)
    assert shared
    body = body[shared.end():]
    phases = body.split("__syncthreads();")
    assert len(phases) == 3 and not phases[2].strip()
    generated.append(f"void stage{stage}(const double* {inp},double* {out},int first=0,int last=16384) {{\n"
                     "for(int blockIdx_x=first;blockIdx_x<last;++blockIdx_x) {\n"
                     f"double {shared.group(1)}[2048];\n")
    for phase in phases[:2]:
        phase = phase.replace("threadIdx.x", "threadIdx_x").replace("blockIdx.x", "blockIdx_x")
        generated.append("for(int threadIdx_x=0;threadIdx_x<64;++threadIdx_x) {\n" + phase + "\n}\n")
    generated.append("}\n}\n")
generated.append("}\n")
pathlib.Path(sys.argv[1]).write_text("".join(generated))
pathlib.Path(sys.argv[2]).write_text(json.dumps(dict(
    original_cuda_sha256=hashlib.sha256(cuda.encode()).hexdigest(),
    original_omp_sha256=hashlib.sha256(omp.encode()).hexdigest(),
    production_sha256=hashlib.sha256(serial.encode()).hexdigest(),
    all_arithmetic_index_statements=1401, all_three_sources_identical=True,
    table_literals_identical=True, stages=3, team_phases_per_stage=2,
    oracle_origin="original CUDA only; OMP/production used solely for lexical audit"), indent=2) + "\n")

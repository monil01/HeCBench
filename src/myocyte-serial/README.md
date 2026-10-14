# MYOCYTE plain-host source reference

Build: make, or standalone CMake. Requires only g++ and libm. Full original
OMP workload: ./main -time 100 (make run), one workload,91 equations,
18 parameter slots,100 output steps. All13 RKF stages, all retries, ECC,
three CAM compartments and FIN execute in plain serial loops. CUDA uses
a different CLI (./main100); OMP is primary here.

Authentic inputs already tracked at ../data/myocyte/y.txt and params.txt
are read without modification. If missing, only the owned ignored data/
fallback is tried. No generated inputs replace the original standard.

Important source limitations are deliberately visible:

- The tracked parameter file has16 values. The original unchecked reader
  repeats its final0.57 value into slots16/17. This exact compatibility
  behavior is explicit, reported on stderr, and retained; no physiological
  replacement parameters are invented. Complete18-value files are accepted.
- Original CAM writes communication fluxes over ECC derivatives0..2 and
  leaves com uninitialized. The minimal source repair writes these fluxes
  to the intended com slots. All91 derivatives and FIN coupling now execute.
- Original RKF stages mutate the prior output row, retries restart from that
  mutation, and solver time anchors remain integer output indices. These
  numerical behaviors, err/h formula, source tolerance and FP32 expressions
  are unchanged. Original NaN/Inf RHS replacement with0.0001 remains.
- Consequently the full authentic standard has102 nonfinite stored values
  (1 NaN,101 infinities), plus very large finite values. This port is verified
  against source semantics, NOT a claim of physically accurate integration.
  Fixing that would require an explicitly different solver/input contract.

Native output.txt preserves every original WORKLOAD/TIME/y label and %10.7e
state format. There is no original native PASS/self-check. Solver/input/
output failures now return nonzero after cleanup. Timing accumulators are
initialized and actual chrono intervals are reported; obsolete GPU labels
are renamed. No thread/offload/GPU/SIMD toolchain or runtime is used.

Private evidence: .porting-state/porting_logs/myocyte-serial/manifest.json,
source_audit.md, source_proof_02.log, independent_final.log, full native/
CMake/SAN logs, mathematical fixtures and CLI failure checks. Source CPU
control uses original model/solver expressions with the same minimal CAM
communication correction and a separately orchestrated four-module RHS.
Independent checks never call production twice as their expected result.
GPU is unavailable; only a read-only CUDA/OMP source audit is claimed.

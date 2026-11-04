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

- The tracked16-value parameter file uses the original Rodinia CPU schema:
  cycleLength followed by three five-field compartments (CaMtot, Btot,
  CaMKIItot, CaNtot, PP1tot). Exactly16 values are normalized into the existing
  internal18 layout: the15 compartment fields, cycleLength, K, Mg. K135/Mg1
  are the explicit original CPU constants. Complete18-value files retain
  those existing internal field positions and supplied values. Neither input
  file is overwritten. Other incomplete counts fail.
- Original CAM writes communication fluxes over ECC derivatives0..2 and
  leaves com uninitialized. The minimal source repair writes these fluxes
  to the intended com slots. All91 derivatives and FIN coupling now execute.
- FIN reads the same internal BtotDyad/CaMKIItotDyad fields as CAM (indices1/2).
  The old CPU16 indices2/3 were inconsistent with the internal18 layout.
- RKF still uses its original13 stages and expressions, then restores the
  saved caller input before returning, matching the original CPU temporary
  semantics. Retries start from the same base and prior output rows are kept.
  Integer output anchors, err/h formula, tolerance, FP32 expressions and
  original NaN/Inf RHS replacement with0.0001 remain unchanged.
- Earlier standard evidence contains102 nonfinite stored values (1 NaN,
  101 infinities). Those before-repair failures remain retained. The three
  corrections above require fresh full numerical review; they do not by
  themselves establish finite or physically accurate integration.

Native output.txt preserves every original WORKLOAD/TIME/y label and %10.7e
state format. There is no original native PASS/self-check. Solver/input/
output failures now return nonzero after cleanup. Timing accumulators are
initialized and actual chrono intervals are reported; obsolete GPU labels
are renamed. No thread/offload/GPU/SIMD toolchain or runtime is used.

Historical private evidence: .porting-state/porting_logs/myocyte-serial/manifest.json,
source_audit.md, source_proof_02.log, independent_final.log, full native/
CMake/SAN logs, mathematical fixtures and CLI failure checks. Source CPU
control uses original model/solver expressions with the same minimal CAM
communication correction and a separately orchestrated four-module RHS.
Independent checks never call production twice as their expected result.
The original CPU16 schema, fixed K/Mg and RKF temporary semantics are pinned
from Rodinia commit761c16c62c8dc20aac6814ae63f6f7095de754b4. HeCBench's raw
CUDA/OMP communication defect is not certified. GPU is unavailable; no GPU
numerical parity is claimed. Fresh verification is recorded separately.

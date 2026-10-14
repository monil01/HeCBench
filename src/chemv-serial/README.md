# Serial CHEMV — source-contract reference with nonfinite limitation

`make run` preserves the original370x370 matrix, two kernels per sweep,
12x32 logical lanes and all1,000 persistent FP32 sweeps. Ordinary C++17 host
Make/CMake, no threads/offload/authored SIMD. Original generated index loops
and FP32 expression order are unchanged; no cached products or skipped sweeps.

Important: original beta2.71+8.28i causes overflow. Every final component is
NaN. The original driver compares a ONE-step CPU result to the1,000-step
result with fabs(diff)>1e-3, which accepts NaNs. This port preserves that
stdout/check behavior and explicitly reports nonfinite counts on stderr.
Native PASS therefore is NOT evidence of finite numerical accuracy.

`make check` independently compares every component of every sweep to IEEE
FP32 primitive equations and a separate actual-source CPU recurrence. Finite
values and infinities are exact bits; NaNs match classification, not payload.
It also tests all370 rows against independent long-double Hermitian complex
math using finite scaled fixtures under the unchanged source absolute1e-3.
Scaling is verification-only: original native inputs/precision/repeats remain.

Diagonal imaginary terms are ignored and upper entries are conjugated exactly
as the source CPU definition specifies. No physical ideal-FP64 accuracy or
dynamic GPU execution is claimed for the overflowing standard.

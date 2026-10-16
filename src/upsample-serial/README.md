# Serial upsample

Plain C++ nearest-neighbor 2x forward and its backward sum, derived from
`upsample-cuda/main.cu` and its CPU reference. No accelerator dependencies.
The flat serial kernels retain CUDA thread-private pointer semantics: offsets
are relative to the original input/output base for each logical thread.
Both spatial implementations, all original block sweeps, repetitions,
seed 0, FP32 order, and standard Make run arguments are preserved.

Native checking now covers every forward element (the source checked only
`B*C*(H/2)*(W/2)`), rejects nonfinite results and exits nonzero on mismatch.
Strict positive CLI and shape/allocation guards are deliberate safety repairs.
The source absolute tolerance remains `1e-4`; no accuracy tolerance widening.

For bounded verification: `./main 2 3 5 7 2`.
Set `UPSAMPLE_CAPTURE` to a **new** path to save all real inputs and the
outputs of all 18 checked and all 18 timed block configurations, outside
timing. `python3 check.py CAPTURE` independently checks the full RNG stream,
all source-order FP32 outputs and mathematical nearest-neighbor/adjoint sums.
No timing, original-size accuracy or GPU bitwise reproducibility is claimed.

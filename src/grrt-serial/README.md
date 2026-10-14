# GRRT serial reference

Original Odyssey FP64 geodesic/RK5/redshift and radiative-transfer equations,
with both1024x1024 tasks and the original adaptive precision/escal1e14.
`make run` writes Output_task1.txt and Output_task2.txt; source has timing
labels rather than a native PASS/FAIL verdict. Make/CMake compile only the
parent translation unit, which includes kernels.cpp.

Both full tasks completed. All6291456 printed result values are byte-identical
to an actual private build/run of the unmodified original OpenMP source with
GPU offload disabled; all are finite. Independent analytic plane geometry
checks all4194304 coordinates at source float/six-decimal output precision.
`make check` adds63 closed-form radial adaptive-RK/redshift/ISCO checks,
maximum error1.42109e-14, also passing under ASan/UBSan.

Kernel bodies are identical to the OMP source after pragma removal. No GPU
execution, independent full radiative-transfer trajectory or improved physical
approximation claim is made. Original upstream notices are retained.

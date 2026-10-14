# Serial Bincount reference

`make run` retains the original10000000-element/100-repeat workload, seeded
float normal input, min/max bin map and six bin counts768 through24576.
Integer increments replace atomics exactly; the historical global/local variant
labels denote equivalent serial reductions, not actual host atomics.

Each bin is checked exactly against the original read-only CUDA CPU reference
with all100 reference repetitions. The expected routine never calls production.
`make check` adds independent signed/out-of-range/boundary/inclusive-upper and
repeated/closed-form integer fixtures. CMake and ASan/UBSan pass.

The49152-byte local-bin budget is explicit source emulation, not a measured
GPU or CPU memory limit. This gives six global and five global/local paths,
all completed with native PASS. No GPU result or hardware-budget parity is
claimed. Invalid degenerate/overflow inputs and numerical failure return nonzero.

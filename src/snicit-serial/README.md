SNICIT-beyond serial reference, derived from IDEA@CUHK (MIT).

The complete original compression pipeline is implemented: dense MNIST
input (D uses256 CIFAR features), threshold CSR layers, seed128 selection,
coarse centroid deltas, active-row filtering, post CSR/centroid augmentation,
recovery, unclipped dense output and strict argmax. FP32 source products and
adds remain separate. No threads, OpenMP, offload or SIMD intrinsics.

Build with `make`, verify stages with `make check`, and run the complete
original A/B/C/D workload with `make run`. Each case defaults to10000 inputs,
batch10000, seed128, thresholds A/B8 and C/D6. Flags retain their original
names: `-k/--benchmark`, `-p/--root_data_path`, `-n/--num_input`,
`-b/--batch_size`, `-t/--threshold`. Invalid values fail instead of silently
clamping or ignoring options. Final partial batches are processed safely.

Standalone CMake builds the same application and closed-form checks:
`cmake -S . -B build && cmake --build build`.

Dataset setup: `make data` obtains authentic CIFAR features/labels from
https://github.com/IDEA-CUHK/SNICIT at pinned commit
0ce20079674a3c6903c0d1bebedce07df8cbcc5c, verifies original Git blob hashes,
and links checked-in ../snicit-cuda/dataset/beyond/{MNIST,networks} read-only.
The local dataset is ignored and must not be committed. Existing mismatching
data are rejected, not overwritten. No raw CIFAR pixels or generated
features substitute for the original256-feature input. The default path
resolves from the compiled source location, so it works from any cwd.
Explicit -p always selects the requested root. Missing/truncated data fail.

Atomic FP32 updates in CUDA do not have a unique cross-thread order. Serial
uses canonical source thread.y/input-stride order for dense layers and
input-row/thread.x/CSR-stride order for sparse layers. No reassociation,
FP64 accumulator, fused product/add or tolerance adjustment is used.
CUDA's uninitialized/stale centroid LUT is initialized anew for each batch.
Strict .03f/.04f comparisons and source's DOUBLE-literal .05 comparison,
positive-only coarse nonempty filter, stored negative-only residuals,
clipping placement and -10000 argmax initialization are retained.

Native SNICIT accuracy/runtime labels are preserved. Timings use actual
steady_clock measurements over the source regions; no unconditional PASS
is printed by inference. `--trace DIR` is an additional diagnostic option
that writes stage FP32 tensors and integer seed/LUT/active-row arrays.
It is disabled for standard timing runs. Independent checks use closed-form
fixtures and separately expressed dense-matrix equations, not a second
production call. GPU comparison is unavailable; source audit only.

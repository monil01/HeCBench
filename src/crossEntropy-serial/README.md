Serial crossEntropy backward reference

`make run` retains the original workload: `./main 100`, tensor shape
128 batches by 81 classes by 8732 positions, FP16 then FP32 then FP64,
10 warmups followed by 100 measured calls for each type. `main` accepts
exactly one positive repeat argument. No data files are required.

The complete three-pass CPU reference is implemented: sparse target-gradient
initialization, class reduction of gradient times prediction, and dense
exponential correction. The supplied inputs named log_softmax are random
values in [0,1]; they are not normalized or replaced with a conventional loss.
FP16 stores IEEE binary16 with round-to-nearest-even, float calculations and
half rounding at the original stores. FP32 uses float. FP64 uses double
values but retains the source's float sum accumulator. Default builds disable
floating-point contraction. This port follows the source CPU reference; the
CUDA fused kernel has different precision/association, particularly its half
intrinsics and FP64-to-float temporaries. Source tolerance is absolute 4e-3.

`srand(1)` explicitly preserves the source's unseeded rand() sequence. Types
share one continuing RNG stream; arrays are initialized in source order.
The actual source random_int macro excludes its upper bound, so production
targets are 0..79 and masks are always zero, though a rand() draw is still
consumed for each mask. Both mask branches and the final target class are
implemented and covered by independent tests.

`make run-smoke` is a separate, explicitly named main-smoke executable with
shape 2 by 7 by 65 and 3 repetitions. It shares the implementation but never
changes standard dimensions or arguments. Smoke does not prove the standard
workload completes within its 300-second metadata timeout.

`make check` checks every gradient against an independent double-precision
algebraic oracle that does not call backward() to produce expected values.
It covers 72 tensor cases, analytic exact answers, masks 0/1/7, all target
classes, zero weights, modified-output and NaN rejection, RNG draw order,
mixed FP64 precision, all binary16 encodings and midpoint rounding. The
oracle uses an independent arithmetic half decoder. Three-pass half rounding
is compared to the high-precision formula with the original 4e-3 tolerance.

Real steady-clock timing excludes initialization, allocation and validation.
All three passes execute in a separate compilation unit for every warmup and
timed call. CPU allocation and timing labels replace GPU-specific labels;
the global benchmarks.yaml GPU regex is intentionally not edited. The CPU
serial time line measures actual independent verification. BandWidth retains
the original logical-byte formula, not a claim of measured memory traffic.
Errors accumulate across types like the source; a failed check returns 1.
See the benchmark-specific manifest/checkpoint for actual standard results
and the separate CUDA availability assessment. See NOTICE for attribution.

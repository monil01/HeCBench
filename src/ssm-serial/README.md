SSM serial reference
====================

`make` builds the plain C++17 program. Original CLI is `./main <repeat>`;
`make run` preserves `./main 1000`, batch32, dimension2048, state8,
sequence1024, SiLU gating enabled and delta softplus enabled.
benchmarks.yaml has no ssm entry. No external input data is required.

`make smoke` builds a separately named smoke-main binary with explicit
compile-time shape2x3x513, state8, repeat2. It exercises a partial second
chunk; it is not standard validation. `make standard-bounded` runs the
actual fixed standard shape with ONE repetition, explicitly not repeat1000.
No default argument, shape or state count has been reduced.

Both full computations are implemented. The base path evolves the eight
hidden states sequentially at each time. The chunked path performs an
inclusive scan of affine pairs(a,b), composing later with earlier as
(a_later*a_earlier, a_later*b_earlier+b_later), then combines its512-item
prefix with the preceding chunk's carry. Partial chunks use only the last
valid position for carry/final-state writeback. Outputs include D*u plus
the state projection C*h, followed by optional SiLU z gate. Delta adds
per-feature bias and uses source softplus log(1+exp(x)), with x>20 cutoff.
All inputs, scalars, products, scans, outputs and states use FP32.

Initialization preserves srand(19937) and every libc rand call in source
array order: u, delta, A, B, C, D, bias, z. Each value uses
lo+(hi-lo)*(float(rand())/float(RAND_MAX)), with original ranges. Initial
states are zero. B/C layout is batch,state,time; u/delta/z/output are
batch,feature,time; A is feature,state. Host-reference verification is
equation-equivalent with a separate state-major traversal, not a call to
either implementation. Source err_y/err_s and strict1e-3 PASS tests retained.

State persistence is deliberate: reference/base checks start at zero;
chunked verification resets to zero; timed base starts with verification's
chunked final state and each repeat retains final states; timed chunked
starts with the final timed base state and also retains it every repeat.
The chunked benchmark allocates/zeros/frees both carry buffers inside each
timed iteration as source does. Setup/reference/checking are untimed.
All timing uses real steady_clock instead of source high_resolution_clock.

`make check` independently expands the causal impulse-response convolution
in FP64, checks outputs/final states against both FP32 paths, analytically
checks repeated state evolution and initial-state dependence, tests all
z/softplus combinations, nonzero initial states, lengths1/4/511/512/513/1025,
and an exact A=0 linear-state case spanning three chunks. No accuracy claim
is based on comparing two calls to one implementation. Threshold remains
strict1e-3 absolute. `make check-standard-samples` also consumes the entire
exact standard RNG stream in source order, capturing batches0/31 and
features0/2047 for independent convolution checks over all1024 positions.
That is sampled standard-input accuracy, not full timed standard completion.

Portability notes: increasing-index FP32 affine scans replace CUB's parallel
tree and host exp/log replace CUDA fast intrinsics; rounding can differ.
CUDA launches all dependent chunks in one grid without grid-wide ordering
of running-prefix reads/writes. The serial version processes chunks in
time order, reproducing the intended recurrence deterministically rather
than a scheduling race. GPU runtime/allocation/copies removed. One output
buffer is reused after each check instead of retaining all output copies;
all values used by each self-check are preserved. Nonfinite errors and
nonpositive repeat are explicitly rejected, closing source NaN-pass/
division-by-zero behavior. Valid CLI/stdout/failure exit semantics retained.

The original1000-repeat CPU workload completed both full computations after
an initial180-second bounded timeout. Mean timings were4212.446561ms base
and3736.196242ms chunked. Both originalfull-shape self-checks passed; no
iterations or persistent-state updates were omitted. Missing GPU execution is
unavailable, never a passing cross-model comparison. No external libraries, concurrency,
GPU headers/runtime or explicit SIMD intrinsics are required.

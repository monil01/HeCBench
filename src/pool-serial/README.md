# pool serial reference: average-pooling backward gradient

This is the original AvgPool **gradient**, not forward max/average pooling.
`make run` restores `128 48 224 224 54 54 100`. All100 physical calls execute
the original OMP gather kernel in its own translation unit, without offload,
LTO, or fast-math. The existing source templates/process classes are retained;
no new template framework, explicit SIMD, threads, cache or formula substitute
is introduced. Actual attributes are NCHW,11x11 window,stride4,padding1,
exclusive=true (divide by the clipped valid area). Every call overwrites the
entire input gradient from zero local accumulators. No warm-up or cumulative
gradient is invented. Source FP32 reciprocal,multiply and ascending ph/pw
addition order remain. The unchanged original CPU reference is separate from
production; `reference.h` is byte-exact to the original CUDA helper.

All source initialization is preserved, including mathematically unused input
and forward-output arrays: srand123; input RNG draws then output RNG draws;
each dy is FP32(input_width*input_height). The independent checker verifies
every actual input/output RNG word with a separate31-word glibc recurrence
and integer IEEE754 nearest-even normalization, plus every actual dy word.
Production does not use the mathematical shortcut that Avg gradients do not
depend on input/output values, or that equal dy makes all NCHW planes equal.

The independent oracle is the **transpose of the window-incidence operator**:
scatter dy/valid_area from each output rectangle to its contributing input
positions in long double. This is distinct from production's input-index
gather/start-end formulas. Every actual gradient is compared to this oracle
and to a complete fresh original CPU replay. Since every actual dy is checked
constant, one independent spatial plane suffices for all6144 identical NCHW
planes, but every actual word in every plane is still checked. Original
spatial maximum real absolute error is about0.0002062081, below the unchanged
native abs1e-3. Variable dy, signed data, NCHW/NHWC, exclusive/inclusive,
clipped/empty windows, tails, guards, data-independence, known exact derivative
and conservation fixtures exercise the original branches. MaxPoolGrad is an
unused original process class; no max-pooling execution is claimed.

`POOL_GRAD_CAPTURE=path` writes ALL five actual arrays; `POOL_GRAD_COMPARE=path`
compares all newly computed fields against an existing frame, never feeds
production input or output. Variables are mutually exclusive. Capture and
verification are outside timing. Host-endian format is uint64 magic
0x504f4f4c47524131, followed by seven int32 shape fields(batch,channels,ih,iw,
oh,ow,repeat), then raw FP32 input,forward-output,dy,actual-dx,CPU-gold arrays.
The full original frame is3842703396bytes, within the explicitly approved4GB
capture budget. It retains final arrays, not100 overwritten intermediate dx
snapshots. CMake executes all100 calls before comparing every actual byte.
`accuracy --standard frame` enforces the original full header and checks every
field/source/math. Full-artifact SAN checks are not a100-iteration SAN native
run. No GPU parity, performance or model-training accuracy is claimed.

Malformed/nonpositive/overflowed source-index shapes, failed allocations,
nonfinite/numerical results and capture I/O now fail nonzero. The original
1e-3 native absolute criterion and stdout/timing shape remain. The original
PaddlePaddle Apache notice is retained locally; no new license grant is made.

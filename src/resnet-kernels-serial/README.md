# resnet-kernels serial reference

Plain C++17 CPU translation of all six CUDA modes. `make run` retains the
upstream mode/repeat pairs `0 100` through `5 100`; the first two repetitions
are warmups. `make smoke` uses three repetitions with the same full dimensions.
`make check` adds an independent accuracy oracle, outside timing.

The copied `data_generator.py` is byte-for-byte the CUDA generator. It uses
unseeded NumPy randomness, as upstream does, and produces the documented binary
float32 inputs, original NCHW weights, transformed weights and folded batch
normalization parameters. These are standard generated benchmark data, not a
substitute fixture or pretrained ResNet dataset. No download is specified.
Generated files remain local and are ignored by git. Preserve them to reproduce
the recorded numbers; deleting them and regenerating produces different inputs.
NumPy is needed only for data generation, not for the C++ executable.

The original CLI is `./main MODE REPEAT`. `--check` is an optional third argument.
Modes 0/1 use 128/256-channel Winograd F(4x4,3x3) on a 16x16 input and produce
14x14 valid outputs inside a zero-bordered 16x16 buffer. Modes 2/3 perform
512->128 and 128->512 projections; modes 4/5 perform 1024->256 and 256->1024.
All projections use 196 pixels. Reduction modes use ReLU; expansion modes do not.
The shared 1024-named files are read by prefix, exactly as in CUDA; weights are
interpreted as input-channel-major by the kernels, with no transpose.

`RESNET_DATA_DIR` selects a data directory (default `data`). `RESNET_OUTPUT`
optionally saves the final float32 output buffer, in the kernel's NHWC order.
`make DEBUG=yes` enables the original per-repetition `Check sum:` output.

## Source semantics and deliberate deviations

Every Winograd input transform, channel product and inverse transform uses
float32 expressions. The channel product sums chunks of 32 before combining
them. The 1x1 sums use float32 Neumaier compensation, with explicit float32 FMA
product residuals and an FMA affine transform. Inputs, products, accumulators,
corrections and outputs remain float32; no double-precision kernel is used.
This deliberate reduction-order deviation avoids cancellation errors that
otherwise exceeded the required accuracy tolerance. Compilation disables
implicit FMA contraction; explicitly requested FMA operations remain enabled.

The CUDA input transform reads rows/columns 16 and 17 in its last 6x6 tiles,
outside its 16x16 allocation. This implementation zero-extends those reads.
Valid output rows/columns 12 and 13 need only input indices 12..15, so the
extension leaves the intended direct-convolution result unchanged. Bitwise
equivalence to undefined CUDA accesses cannot be established.

Mode 5 uses `kernel_256_one_1024`'s full affine index:
`part * 256 + in_channel == oc`. Scale and bias are distinct for every output
group, as in mode 3. The serial kernel and its optional oracle use this index.
The ordinary unused `bias_128.bin` load is retained. No standalone convolution
bias is added; the CUDA kernels only apply the folded scale and bias.

Input loading is excluded from timing, as upstream. Kernel timing includes
all computational stages. Total CPU timing includes workspace allocation,
initialization, final result copy and workspace release; device allocation and
transfer are replaced by CPU workspaces. Original inconsistencies in whether
CUDA frees are inside total time are normalized. CPU timing labels describe
the measured work. Checks and dumps are outside both timers. Invalid CLI, short
files and nonfinite parameters now fail with nonzero status; upstream could
report success for missing files or compute undefined timings for repeat<=2.

## Accuracy evidence

The optional oracle computes direct 3x3 convolution in double precision using
the original NCHW weight files, bypassing all Winograd routines. For projections
it computes separate double-precision dot products. All valid outputs and the
Winograd zero border are checked. The upstream `output_checker` helper is never
called by its driver; there is no original PASS/FAIL contract. The oracle reports
the count exceeding its helper's 1e-5 threshold as diagnostic information.

Acceptance uses `1e-3 * max(1, abs(reference))` for every mode, without an
additional roundoff allowance. All six full-size modes pass this tolerance
on the recorded upstream-generated data. The oracle prints violations of both
the original diagnostic helper threshold and required default tolerance,
plus maximum error and the ratio to that tolerance. A failure
returns status 2. Logs and the manifest under
`.porting-state/porting_logs/resnet-kernels-serial/` record observed errors,
standard/smoke commands and CUDA comparison availability.

This is a plain C++17 serial implementation of the complete DCNv2 example in
`../convolutionDeformable-cuda/main.py`, including the ordinary offset/mask
predictor, sigmoid, deformable sampling, output convolution, mean loss, all five
DCNv2 gradients, and predictor convolution gradients. No native dependencies or
parallel runtimes are required. PyTorch/NumPy are verification-only dependencies.

`make run` preserves the original no-argument workload: seed 0, float32,
N=100, C=64, O=64, H=W=128, kernel 3x3, stride/dilation 1, padding 1, two
deformable groups. `make smoke` explicitly selects N=10,C=O=4,H=5,W=6.
`make check` compares every output and derivative against independent double
precision PyTorch Conv2d/grid_sample autograd. No external dataset is needed.

Initialization uses the source CPU MT19937 stream and its 16-element Box-Muller
layout for input, then uniform weights in +/-1/sqrt(C*KH*KW). Bias and predictor
parameters are zero; the predictor constructor's discarded random draws are
consumed. Scalar libm replaces PyTorch's CPU AVX polynomial approximations.
This is numerically checked rather than claimed bitwise identical.

Target initialization uses seed-0 Philox4x32-10 and the installed PyTorch CUDA
uniform grid-stride mapping and cuRAND float conversion, including CUDA's fused
range conversion. Because CUDA's grid cap depends on the actual device,
`--cuda-threads N` selects that cap (a positive multiple of 256). The deterministic
default is **261120 virtual threads**. It is a declared virtual geometry, not a
measurement of an available GPU. For exact source-device target replay use
`floor(maxThreadsPerMultiProcessor/256)*multiProcessorCount*256` from that device.
All gradients are independent of target values for this particular mean loss;
the printed mean error includes the chosen target stream. GPU-sequence parity
for the default geometry remains unverified when no GPU is available.

All tensor arithmetic and gradient accumulation use float32. Mean reduction
accumulates the float32 target-output differences in double (the original
PyTorch reduction is float32 and parallel). CUDA atomics become ordered serial
scatter additions. The CUDA col2im wrapper passes pad_h twice; the serial input
gradient retains this source behavior, which is immaterial for standard equal
padding. Independent oracle cases use equal padding. The original benchmark has
no accuracy selfcheck or tolerance; tests use abs(actual-expected) <=
1e-3*max(1,abs(expected)) with no weakening. Native finite checks are explicitly
labeled; they are not represented as an independent accuracy check.

Standard and seeded smoke runs additionally verify selected output and input
gradient elements with direct double precision convolution dots and gradient
gathers, independent of the production column matrices and scatter loops.

The backward timing measures exactly coordinate/mask gradient computation,
input scatter and im2col reconstruction, as the CUDA source does. Setup,
matrix products, weight/bias gradients, predictor backward and verification are
excluded from that timing. A second measured line covers all forward/backward
stages and per-sample scratch allocation (excluding initialization, dump I/O,
and the measured duration of finite/numerical checks).

The constant upstream derivative -1/(N*O*OH*OW) permits computing the identical
column-gradient value once per column row, and reusing identical weight/bias
gradient dot products across output channels. Zero predictor weights skip zero
products, including its exactly zero input gradient contribution. Every
predictor parameter gradient is still computed; nonzero predictor fixtures
exercise the general input-gradient path. These are algebraic reuse, not omitted
stages. Samples are processed separately to bound temporary memory.

Additional diagnostic interfaces:

- `--dump FILE` writes named full tensors and gradients (large for standard).
- `--fixture FILE` reads a separate verification fixture: 14 integers
  N C O H W KH KW SH SW PH PW DH DW G, followed by float32 tensors in order
  input, weight, bias, predictor_weight, predictor_bias, target, each NCHW or
  output-channel/input-channel/kernel-major as appropriate. Trailing input,
  nonfinite values and invalid shapes fail. Stride/dilation variations are test
  extensions; standard source parameters remain unchanged.

No CUDA reference directory is built, cleaned, or modified by these targets.
See the private porting checkpoint for actual commands, results and limitations.

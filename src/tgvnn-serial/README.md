Plain serial CPU TGV + nuclear-norm MRI reconstruction.

Build with `make`; `make run` uses the original checked-in Pincat image
and mask (128 x 128 x 50), the original parameters and all 500 iterations.
Run from this directory, as with the original local Makefile. The two
default data paths point into the read-only CUDA data directory. No downloads
or synthetic standard inputs are needed. Output is the original four-dimensional
complex-float RA file, with low-rank and sparse components in the fourth axis.
All original options are accepted. -G and -B retain their printed values but
have no scheduling effect on a serial CPU.

The CUDA src/main.cu is the authority: scalar kernel bodies retain their indexing,
projection signs and weights, all primal/dual updates, continuation schedule,
extrapolation and SER reporting. NULL FFT embedding arrays select contiguous
spatial batches; the explicitly supplied advanced strides are ignored. See
[cuFFT's layout contract](https://docs.nvidia.com/cuda/cufft/index.html#advanced-data-layout).
The original temporal negative adjoint leaves its endpoints unscaled by mu.
That endpoint behavior is intentional here. The normalization selects the BLAS icamax
element by |real|+|imag| and scales by that selected element's |real|.

The FFT is a scalar float mixed-radix transform (radix-2 butterflies for the
default dimensions), with the original transform signs and normalization.
Nuclear shrinkage computes A V max(1-beta/sqrt(lambda),0) V^H from a scalar
complex Hermitian Jacobi eigensolver for A^H A. Its work arrays use double
precision to reduce Gram-matrix conditioning error; singular-value shrinkage
and benchmark input/output arrays use float, as in the source. Norm reductions
use double accumulation before returning float. These CPU numerical-library
substitutions do not promise bitwise CUDA equality. All accuracy checks use
the unchanged 1e-3 * max(1, abs(expected)) tolerance.

The timed region, like the source, includes reconstruction workspace/setup,
normalization, sampling, all iterations and final SER computation. RA input
and output and the two main output allocations are outside it.

Two source helper defects are fixed: -m has a break rather than falling through
to the output option, and RA transfers check short reads/writes. The output
buffer is freed once, by save_rafile. Valid source inputs and output layout
are preserved; unsupported/truncated RA files and invalid dimensions or
parameters are rejected before entering the computation.

Independent verification:

- `python3 verify.py ./main`: distinct smoke data, dense Fourier bases and
  incidence matrices plus NumPy SVD, checking every output component of
  24 complete small reconstructions, including non-unit mu and complex masks.
- `g++ -std=c++17 -O2 math_check.cpp ra.cpp -o /tmp/tgvnn-math && /tmp/tgvnn-math`:
  direct double DFT and analytic diagonal/rank-one nuclear shrinkage.
- `python3 verify_standard.py pincat_recon.ra <standard-run-log>`:
  full standard output header/shape/finite checks and independent NumPy FFT
  zerofill and output-derived reconstruction SER checks.

There is no OpenMP implementation and the current host has no nvcc or NVIDIA
device. GPU comparison is documented unavailable; original sources were only
read. Per-benchmark manifests and execution evidence live in the assigned
.porting-state/porting_logs/tgvnn-serial directory.

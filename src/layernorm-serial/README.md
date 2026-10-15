# LayerNorm serial reference

`make run` preserves BOTH original OMP Make commands:

```
./main 8 1024 768 2000
./main 8 1024 12288 2000
```

Each uses the actual OMP driver's six block-size cases32,64,128,256,512,1024,
one correctness invocation each, then ALL2000 physical timed invocations per
case. No shortened shape/repetitions, result caching or analytic production.
Kernel, original CPU reference and driver are separate translation units,
compiled without LTO. Repeated external calls cannot be removed as dead stores.

The complete original OMP body is retained. OpenMP specifies no reduction
tree: canonical serial order here is ascending-channel FP32 left accumulation
for mean and centered population variance, identical to the original CPU
reference. All B*T rows and C channels are visited. Epsilon1e-5f, sqrtf,
division and affine expression order are unchanged. Block size controls OMP
scheduling, not an alternative mathematical formula; all six cases still do
all physical work. This is not a generic alternate normalizer.

Read-only CUDA audit: CUDA has a DIFFERENT driver with three variants across
six blocks: unroll4/1 block two-pass with XOR warp/block reduction, warp
two-pass, warp raw-moments variance. Its rsqrtf/cooperative-group order differs.
Those variants are not selected by the original OMP/current serial driver.
This port preserves the OMP benchmark, does not claim CUDA variant timings,
GPU equality or execution. GPU unavailable; source audit only. Original MIT
license/copyright is included in LICENSE.

Original srand0 and every rand float draw/order retained: input then weights
then biases, rand()/(float)RAND_MAX*2.f-1.f. Native FP32 effective tolerance is
UNCHANGED1e-5f+abs(reference)*FLT_EPSILON for out/mean/rstd. Strict positive
CLI/index checks, explicit nonfinite failures and typed RAII allocation are
P1 safety changes; source benchmark random inputs are finite. No tolerance
widening or production precision change. Native normal stdout/timing labels
are retained. CMake targets are plain host C++17, no OpenMP/vendor dependency.

`make accuracy`; `./accuracy --fixtures` checks all blockcases and channel
tails, constants, affine values and epsilon-aware shift/negative-scale
identities, original CPU exact fields, independent integer glibc RNG/rounding
and long-double mean/centered population variance/affine math. The oracle is
not linked into main and is not the production function called twice.

Optional untimed `LAYERNORM_CAPTURE=/owned/path/prefix LAYERNORM_RUN=label`
records complete real arrays, not subsamples. One canonical record per shape
stores input/weight/bias, actual CPU out/mean/rstd and actual kernel output/
mean/rstd. Every later pre-check and post2000 blockcase byte-compares ALL nine
arrays to that record and appends a phase/block/repeat ledger. This exploits
verified exact identity of canonical OMP block results, not an assumption or
hash-only check. Inputs are constant and outputs overwritten every call;
intermediate overwritten2000-call buffers are not claimed stored. The actual
2000-call loop remains intact/opaque. CMake compares all actual results with
the same record, avoiding duplicate raw files. `./accuracy --state FILE`
independently checks every actual RNG float, replays source CPU fields and
checks all means/rstd/outputs with long-double math at native tolerance.
Two full records occupy about1.29GB total, below6GB; no other artifacts deleted.

Private logs hold every gate/failure, source token audit, executable callsite
evidence/noLTO, exact fullstandard foreground queue/PIDs/exits, freeze hashes,
disk usage, manifest and coordinator checkpoint. Generated binaries/objects
and private state must not be committed. Coordinator reviews/commits.

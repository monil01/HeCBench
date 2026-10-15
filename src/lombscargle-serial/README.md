# Lombscargle serial

`make && make run` executes original `./main 100`: **100 physical calls**, each
with 1000 samples and 100,000 frequencies. OMP, CUDA Make and metadata agree.
No RNG or external data is used. The Python comment in the source is not the
actual driver: source input grids are FP32
`x[i]=0.01f+i*(31.4f-0.01f)/1000`, `y[i]=2.f*sinf(1.f*x[i]+1.57f)`,
`f[i]=0.01f+i*(10.f-0.01f)/100000`. Endpoints are exclusive. Frequencies are
angular frequencies: no extra 2pi factor. No centering or floating mean.
`y_dot=2.0f/1.5f` is a fixed multiplier, **not** signal-energy/variance
normalization; power need not be <=1.

Production `kernel.cpp` preserves the entire original point body, including
FP32 phase multiplication, `sincosf`, five ascending sample sums, `atan2f`
tau, phase rotation and exact power expression/operator parentheses. It never
calls the CPU reference. Each physical call recomputes every sample/frequency;
no cached bases, powers or phase offsets. Separate TUs/no LTO prevent outer
repetition hoisting. Only scalar C++ arrays/loops, no authored templates,
SIMD, threads or GPU runtime.

CUDA's unusual literal grid expression is preserved:
`((100000+255)/256*256)` **blocks**, each256lanes: 100096blocks and
25,624,576logical lanes per call. All guarded lanes and original grid-stride
logic are represented, not silently replaced by391blocks. No cross-lane
shared/barrier work exists in this kernel. The OMP point arithmetic is the
same. Source-body audit checks OMP/CUDA/production/test-state bodies exactly
after whitespace, without discarding arithmetic parentheses.

The original native CPU verifier remains, with absolute epsilon **1e-1f**.
Finite standard source/production results must agree; invalid repeats fail
before allocation, native FAIL exits nonzero, and NaN/Inf cannot silently
pass the comparison. Production arithmetic itself is unchanged: zero
frequency or rank-deficient sampling can still produce NaNs from source
tau/zero denominators. Fixtures preserve and document those results rather
than replacing them with a pseudoinverse solution. CPU `sincosf` is host libm;
GPU hardware execution is unavailable. Read-only CUDA audit and CPU evidence
are not claims of GPU bit parity or identical device contraction/transcendentals.

`make check && ./check` validates original-source states/output, independent
long-double unrotated two-column least-squares projector and Gram-Schmidt
geometry, known sinusoids, time shifts, quadratic signal scaling, uncentered
constants, zero/rank deficiency, tails and actual logical work. Test-only
`source_cpu.cpp` includes the actual read-only OMP CPU helper with its driver
renamed and NEVER invoked; it compiles without OpenMP/offload enabled.
Independent math uses neither source tau nor production FP32 sums. For
full-rank columns c=cos(f*x),s=sin(f*x), it computes
`0.5*y_dot*(S*U^2-2*D*U*V+C*V^2)/(C*S-D^2)`, with LD dot products C=c.c,
S=s.s,D=c.s,U=y.c,V=y.s. Rank-one ideal projection is diagnosed separately
from singular source outputs. Full original-scale oracle checks all100000
frequencies/1000samples with the unchanged original absolute0.1 threshold;
maximum observed FP32-vs-projector error is0.00364470652153, not zero or an
assertion of universal accuracy for arbitrarily ill-conditioned inputs.

Optional `LOMB_CAPTURE=new-file`, `LOMB_ORACLE=prepared-oracle`,
`LOMB_PROGRESS=new-log` enable exhaustive audit. Every physical call stores
ALL9FP32 fields for EVERYfrequency: xc,xs,cc,ss,cs,tau,c_tau,s_tau,power.
All inputs and final actual native CPU results are also retained. No sampling
or lossy encoding: original100calls require about361MB, under2GB. The observer
compares every actual field with the fully source/independent-math-validated
oracle but never supplies production values. Its I/O/comparison time is
excluded from compute timing; real scalar state-export overhead remains.
`./check --prepare new-oracle` is untimed original-scale source/math validation,
not a reduced native standard. `./check --standard capture oracle` decodes all
100 actual calls, compares all90million raw fields, authenticates all inputs
and native CPU outputs and checks physical sample/trigonometric work receipts.
Standalone CMake builds `lombscargle-serial` and `lombscargle-serial-check`.

# Serial QKV permutation reference

Plain C++17 extraction of the OpenMP/CUDA QKV layout permutation.
Input [B,T,3,H,D] becomes [3,B,H,T,D], T=1024, C=768, H=12, D=64.
Production is the original OpenMP loop without its pragma, in its own
translation unit; the original nested CPU reference is separately owned.
All six block-size cases (32 through1024), six correctness calls and
100 timed calls per case remain at the original batch8 standard:606calls.
Block size controls source launch geometry; the OpenMP body visits the
same valid output indices for each, with no authored permutation cache.
A call counter adds one increment inside each kernel call; this reference
does not claim accelerator-equivalent performance.

Initialization retains implicit libc seed1, five original allocations,
all9S rand draws, their order, and the literal original normalization
expression (float division followed by double *2-1). Unused initial
output/reference values are not skipped. Independent validation uses a
31-word libc recurrence and integer IEEE nearest-even conversion.
Reproducibility is qualified to this selected glibc/RAND_MAX=2147483647
platform, not every C-library RNG. The original 1e-6+abs(gold)*FLT_EPSILON
criterion is unchanged; nonfinite actual results and invalid CLI/OOM/I/O
now fail instead of passing vacuously.

Make: make all accuracy; make run (8 100).
Standalone CMake Release builds permute-serial and permute-accuracy.
accuracy fixtures check arbitrary binary32 payload copies, canaries,
all six block sizes, small/tail dimensions and an independently enumerated
input-coordinate mapping with full bijection checks.
accuracy --standard FILE checks the entire original saved frame and
accuracy --capture FILE accepts a bounded frame. Neither invokes production.

PERMUTE_CAPTURE writes an exclusive host-endian binary evidence frame:
u64 magic, u32 batch/repeats, u64 initialization draw count/digest,
all3S actual input floats, 3S actual CPU-reference floats, 3S actual FIRST
production floats, then12 records (u64 block size, phase, call count).
All six correctness outputs and six final timed-case outputs are compared
byte-for-byte to the ACTUAL first output before their records are written.
The native source comparison is also performed for every observed output.
This is lossless deduplication after complete actual comparisons, not
regenerated expected data, and is never an input to production.
Initialization's overwritten arrays have a whole-actual-float digest,
not archived individual initial words; actual production input is fully
archived and independently checked word-by-word.
No snapshot/accuracy claim is made for every intermediate timed repeat.
PERMUTE_COMPARE performs full frame/byte comparison in another native run
without another large capture. Evidence I/O and validation are outside clocks.

PERMUTE_FAIL_ALLOC=1..5 and PERMUTE_TEST_NAN are explicit diagnostic fault
hooks only. No GPU execution or floating-point arithmetic oracle is claimed:
the production operation is an exact bit-preserving permutation, including
arbitrary IEEE payloads tested in controlled fixtures.

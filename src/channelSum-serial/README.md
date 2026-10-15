# channelSum plain scalar reference

## Original workload/source mapping

Default Make restored to **`./main 224 224 100`**, also the original OMP/CUDA
recipes and metadata. Original matrix is all N=1,4,16,64 times C=32,128,512,
both NHWC then NCHW on the **same flat input**, every100physicalcalls/layout.
Each call starts fresh local per-channel sum AND sumsq, writes both int32
arrays. Across12shapes:2400calls,2866053120generatedinputwords,
573210624000logicalinputvisits; no warmups/cache/subsample/repeat reduction.
RNG is unchanged srand(numel) then exactly numel rand()%256 draws per shape.
Input/scoring/array geometry are selfcontained; no external data needed.

Production uses preferred original OMP channel-outer loop domains and indices
with scalar reduction; no authored threads/atomics/SIMD/templates. The existing
scalar bodies are in an opaque separate TU; noLTO/vectorizers disabled, so
all100repeatcalls survive. Reference is separately adapted original CUDA
reference.h loops, not production called again. FulloriginalOMP/CUDA including
allhelpers/licenses/recipes/metadata inspected. Original LICENSE retained.

CUDA NHWC256lanes partition i=lane+k*256 for each channel. NCHW dispatch uses
(dimX,dimY)=(1,128),(2,64),(4,32),(8,16) depending HxW; its n=x+k*dimX,
hw=y+j*dimY partition all batches/pixels. CUB shared partials reduce both fields
and lane0 publishes. Serial OMP loops include every same term; under the
explicit ring policy, reduction grouping/order cannot change either result.
No generic reduction/library production replacement or omitted stage.

## Explicit P1 word policy, NOT widened biological/statistical outputs

Original C++ signed int square accumulation overflows on the full standard.
Inherited UBSan demonstration (40000values255) is retained in private logs.
As authorized, use **uint32 accumulators/products** and decode the final bits
to int32 with a defined in-range int64 subtraction. Output width, work,
operation families and native sum predicate stay unchanged. This selects
32-bit CUDA word-add/multiply semantics; **not** a proof of literal original
undefined signed C++ or GPU compiler behavior. No -fwrapv, precision upgrade,
clipping/absolute-square substitution/new tolerance. Values0..255 make individual
products<=65025; only cumulative word overflow matters for generated inputs.

Native source verifies sums only, abs difference<=1, and calls CPU reference
with the production square array, overwriting it. Serial preserves that
native sequence/predicate, but saves BOTH actual arrays before overwrite.
The checker difference is evaluated in a wide guard to avoid UB on bad test
data, without changing tolerance or any reduction result. Exact supplemental
math checks both fields (strict bits), independent of native's weak predicate.
Signed word outputs are **not** advertised as exact unbounded integer moments:
the independent checker separately reports max wide sums/squares and numbers
of square channels exceeding INT_MAX/UINT32_MAX. Expected words are the low32
bits of these unbounded moments; negative signed representations are normal.

CLI rejects malformed/zero/negative arguments and dimensions whose full N64,
C512 index/numel would exceed sourceint range. All original args unchanged.
Allocation/I/O/native failures return nonzero and allocations are released.
Logging flushes after shape/verification lines outside original kernel timing.

## Full evidence within authorized4GB budget

Optional CHANNEL_SUM_CAPTURE_DIR points to an existing private directory.
Each actual input int0..255 is range-checked and losslessly stored in one byte
(identity256-word dictionary), NOT expected/regenerated input or sampling.
Inputs are captured once and reused across both layout interpretations, just
as source does. Before each CPU overwrite, both actual sum/sumsq arrays are
stored raw int32. All capture is outside kernel timing.

12inputfiles +24layoutoutputs, expected full size**2866097040bytes** including
headers (rawintinputs alone11464212480bytes). No duplicate giant datasets or
other artifacts are deleted. Input header7native uint32 words: magic0x31495343,
N,C,W,H,repeat,numel, followed by every byte. Outputheader6native uint32:
magic0x314f5343,N,C,W,H,repeat then Cint32sums and Cint32squares. Current host
little-endian, int32staticassert. All bytes/EOF/metadata are verified.

## Independent accuracy/provenance/gates

`make check` runs53focusedgates, never original standard: native and standalone
CMake, all12smallshapes/bothlayouts/bothfields,11,617,164source/mathfixtures,
unmodified upstream reference in its defined domain, ASan/UBSan, CLI,
allocation1..4/open/write/close, malformed/truncated/trailing/input/eachfield
captures. Fixtures include zero/255/impulses/indexpatterns, boundary/tail
dimensions, C128/512, repeated calls that must reset, signed and unsigned
overflow including wide known sum2167500000/square552712500000.

Genuine independent oracle scans physical storage once to build per-value
histograms under each layout's coordinate map. Exact uint64 dot products
with value/value² produce nonmodular moments; integer count/variance identities
and projected uint32 bits are checked. This is not production twice or a
scalar floating solver. Fullactual checker replays source srand/rand for
**everyinputword**, reconstructs allcapturedinputs, compares all24actualfields
to distinct original-source CPU loops and independent histogram/wide truth.
Source arithmetic adapted only by the documented ring policy; original files
are immutable-baseline hash audited (552d6d7ac5ad395aa94e1790d75a27e80d9901e1).
No hardware CUDA/offload cross-run or literal UB parity is claimed.

One managed foreground standard launch: `python3 check/run_standard.py`.
It freezes sources/defaultbinary/oracle/upstream, records sole IDs/logs/real
exits/runtime, automatically runs full actual math and checksum validation.
Never mark standard PASS before native0+allactualmath0+freeze0. Completed
focused root check (NO new native): `python3 check/run_standard.py --verify`.
Private manifest/checkpoints/errors/logs are in
`.porting-state/porting_logs/channelSum-serial/`; root owns review/commit.

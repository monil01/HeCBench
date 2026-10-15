# Serial Floyd–Warshall reference

Build `make main accuracy`; `make run` uses the original `./main 1024 100 16`.
All100 physical closures execute every1024 k-pass and every y/x pair, even
after closure is idempotent:107,374,182,400 candidate evaluations per100run.
Block16 controls node-count rounding, not the number of passes/closures; the
OMP source body is k/y/x, not a new blocked/reordered solver. No authored
SIMD, threads, new templates, library replacement or converged-graph shortcut.
Separate non-LTO kernel TU and GNU noipa prevent repeated-call elision.

`srand(2)`/`rand()%201` initializes ALL cells including overwritten diagonals.
Diagonals become zero. The graph is directed: the mirrored assignments only
initialize `path[i,j]=i`, NOT edge symmetry. Original host distances remain
unchanged until final device copyback, so each repeat copies the original
matrix outside the compute clock. Working paths persist between repeats.
FP32 nanosecond timing accumulation, source seconds expression, native CPU
reference and exact distance PASS/FAIL are preserved. The original returns0
even after FAIL; validation runners also require the actual PASS output.

Unsigned arithmetic is source-literal. Actual complete-graph weights0..200,
diagonal0 and strict-decrease updates imply every distance remains<=200 and
every candidate sum<=400, without unsigned wrap. No general overflow/infinity
semantics are added. Disconnected fixtures use a safe finite sentinel1000000;
they do not claim arbitrary UINT_MAX infinity support.

Paths store intermediate split vertices, NOT next hops. A row-index sentinel
means an original direct edge; otherwise recursively split at k. Strict `<`
preserves source ties. The original accelerator allocates path storage without
copying initialized host paths, leaving unwritten entries undefined. This
serial version retains the existing defined row-index initialization once
(P1), not a claim about undefined GPU entries. Source CPU path bits AND actual
recursive original-edge witnesses are checked. Canonical sequential k ordering
matches the CPU helper/CUDA stream intent, not arbitrary OMP nowait races;
no measured GPU parity, concurrency, hardware-instruction or performance claim.
Complete original AMD permissive notice is in LICENSE and derived sources.

`./accuracy --fixtures` checks729 exhaustive directed three-node graphs,
zero edges, ties, asymmetric/disconnected known cases, guards, physical repeat
distance reset/path persistence and4096 actual glibc RNG values. Independent
dense Dijkstra checks every pair; all triangle/direct-edge certificates and
recursive split-witness costs/termination are exact, no tolerance.

RNG validation is pinned to this host's glibc2.39 default TYPE3 context:
independent mathematical Park–Miller initialization plus unsigned lag31/lag3
recurrence and low-bit discard, not another rand/random_r invocation. Primary
provenance: [random_r.c](https://raw.githubusercontent.com/bminor/glibc/glibc-2.39/stdlib/random_r.c),
[random.c](https://raw.githubusercontent.com/bminor/glibc/glibc-2.39/stdlib/random.c),
[rand.c](https://raw.githubusercontent.com/bminor/glibc/glibc-2.39/stdlib/rand.c).
Other libc implementations may generate different inputs and need a new oracle;
production deliberately still calls the actual source libc rand.

Optional `FW_CAPTURE=/new/file ./main 1024 100 16` opens exclusively and captures
every actual pre-overwrite rand draw, initialized distance/path, first closed
distance/path and authentic reference distance/path. Before EVERY physical
closure it checks whole reset distances/persistent paths; after EVERY closure
it bit-compares both entire matrices before lossless repeat encoding. No
sampling or captured value feeds production. This captures all logical
post-repeat states, NOT all intermediate k-stage histories. Each full100
capture is29,364,236bytes; fullshape1 is29,360,276bytes.
`./accuracy --validate ACTUAL_CAPTURE` checks all records/RNG/whole source bits
and genuinely independent Dijkstra/triangle/witness math. `--ledger` omits
the costly graph math and requires prior full math plus unchanged evidence.
Observers/copies/I/O are outside compute timing; these are serial CPU timings.

Standalone CMake: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` then
`cmake --build build`; targets `floydwarshall-serial` and `floydwarshall-accuracy`.
CLI rejects nonpositive/malformed args and source integer-size overflow before
allocation. Positive source node-count rounding remains intact.

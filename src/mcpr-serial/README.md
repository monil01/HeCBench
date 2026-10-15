# MCPR serial reference

This port retains the three source FP64 Monte Carlo argmax kernels. It does not
replace simulation by an analytical probability solver.

```sh
make -C src/mcpr-serial
make -C src/mcpr-serial run
# Original: ./main ../mcpr-cuda/alphas.csv 10, from the serial directory
```

There are 26,280 rows, 21 classes and 10,000 normal draw vectors. The source
`std::mt19937(19937)` and `std::normal_distribution<double>(0,1)` generate all
210,000 draws once, then all physical kernel calls use those same arrays as
the original does. Every variant physically repeats its entire computation
10 times: row-major; transposed unit-stride; and transposed shared storage.
The first two retain 137 logical blocks of 192 lanes, the third 274 blocks of
96 lanes, including tail guards. Shared arrays have disjoint per-lane count
and score slices; there are no cross-lane barriers, reads or reductions in
this source. Scalar lane traversal preserves all additions, comparisons,
double counts, division and publication. No probability or score table caches,
reduced draw counts, skipped variants/repetitions, threads, SIMD or offload.

For each row/draw, compute all `alpha[k]+rand[k]`. The source initializes its
argmax to the last class, then scans earlier classes with strict `>`: the last
class wins a tie involving it; otherwise the lowest maximal earlier class wins.
Counts are normalized by 10,000. Transposes and both source CPU references occur
in their original positions outside kernel timing. Native validation retains
the original absolute `1e-3` threshold, additionally rejecting nonfinite output
and returning failure when a native check fails. Full capture validation is
exact and does not use that tolerance.

## Authentic CSV and source parser repair

The authentic comma-separated file has 26,280 rows and 551,880 FP64 values.
The original `%lf` reader never consumes commas and silently leaves subsequent
values uninitialized. This port explicitly loads every CSV value, checks the
exact shape and rejects malformed/nonfinite data; undefined original reads are
not claimed as GPU parity. The available read-only `../mcpr-cuda/alphas.csv`
hash matches decompression of tracked original `alphas.csv.bz2`:
`d5e07475a894cd08a904383c9c6c71a43241a7455edf3ac57c049ddcb26f564b`.
No input is synthesized or written to a nonserial directory. If the CSV is absent,
recover the tracked original only into an owned ignored path:

```sh
mkdir -p src/mcpr-serial/data
bzip2 -dc src/mcpr-cuda/alphas.csv.bz2 > src/mcpr-serial/data/alphas.csv
make -C src/mcpr-serial run INPUT=data/alphas.csv
```

## Validation and limits

```sh
make -C src/mcpr-serial accuracy check
bash src/mcpr-serial/validate.sh
# Once only after bounded gates and source freeze:
bash src/mcpr-serial/run_standard.sh
```

Private evidence is in `.porting-state/porting_logs/mcpr-serial/`. The standard
runner has a durable once guard, actual native/accuracy/pipeline exits, hashes
and final verdict. Do not duplicate a live standard or remove its guard.
`MCPR_CAPTURE=/absolute/path.bin` observes raw count values immediately before
division and records every physical call's counts/probabilities after timing,
plus full inputs, draws, both transposes and both native CPU reference outputs.
Count observation adds stores, not alternative arithmetic or cached work.
Each call's kernel duration is accumulated separately so capture I/O stays
outside timing; source times the aggregate loop. Descriptive CUDA-derived timing
labels also satisfy the catalog's unitStrides regex. Timing is not GPU parity.

`accuracy input.csv capture.bin` checks every input against a separate CSV parser,
every normal draw against source RNG and (on libstdc++) an explicit MT recurrence
and polar-normal transform, every captured transpose, both independently rerun
source references, and every physical count/probability against source and a
separate maximum-plus-tie-priority integer histogram specification. The source
references are recomputed once per source layout, just as native references are;
all 30 actual production calls are captured and compared in full. Mathematical
checks enforce every row's integer vote sum, exact count/M normalization and
probability bounds, with a separate long-double argmax assessment. This validates
the finite Monte Carlo estimator, not exact underlying population probabilities.

Bounded tests cover 50 controlled/exhaustive/tail/probability cases, all three
variants repeated twice: known winners, zero probabilities, complete and partial
ties, symmetric cyclic draws, common shifts/scaling, all 27 ternary score
triples, infinities/NaN comparison semantics, and 95/96/97/191/192/193-row tails.
Nonfinite fixtures test source comparison behavior only, not a meaningful
nonfinite Gaussian model; real CSV input must be finite. Two-class fixtures use
the known Gaussian-difference law only for independent validation with an
explicit Hoeffding statistical bound (tail budget 1e-9 per fixture), never as a
production substitute or native tolerance relaxation. ASan/UBSan, standalone
CMake/CTest, full-input/RNG and CLI rejection checks are bounded gates.

FP64 source arithmetic is unchanged; contraction and compiler vectorization
are disabled. `normal_distribution` is implementation-dependent across C++
libraries; exact stream checks apply to the installed library, not an assertion
of cross-library or measured GPU equality. No tighter Monte Carlo accuracy,
global statistical inference or measured accelerator speedup is claimed.
Original source CPU loops are retained locally in `reference.h`; repository BSD
notice is included as `LICENSE`. No nonserial include/build dependency is needed.

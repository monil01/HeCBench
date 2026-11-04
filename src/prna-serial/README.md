# Serial PRNA

Plain scalar C++17 port of prna-omp, audited against prna-cuda. Build with `make`
or `cmake -S . -B build && cmake --build build`. No OpenMP/stub, threads, authored
SIMD, offload compiler, or fast-math flags are needed. Source FLOAT (FP32) storage,
energy expressions, parameter conversion, and observable precision are retained.

`make run` retains the original command `./main ../prna-cuda/HIV1-NL43.seq`.
When that file is absent, only that exact standard path falls back to the identical
authenticated `.data/HIV1-NL43.seq`. `DATAPATH` overrides the table directory;
otherwise the original `../prna-cuda/data_tables` is tried before owned
`.data/data_tables`. Other input failures are not replaced with synthetic data.
Use the repository PRNA DVC artifacts `HIV1-NL43.tar.gz` (MD5
670d08f7244957c65b53fba03a11d82e) and `data_tables.tar.gz` (MD5
6f4e61c747d87f9db9ede78c3ffb74a2), extracted into `.data/` if necessary.

This computes a thermodynamic partition function in negative-log Boltzmann space,
not minimum free energy. Every diagonal runs hairpin/stack/exterior/multibranch,
internal-loop, coaxial, WL/W, XL, Z, X/YL/Y, and W5/W3 stages, then the original
pair-probability and ProbKnot outputs. All logical teams become scalar i loops;
all 128 source lanes are visited with the original partitions, including the
8x16 internal-loop mapping. Seven explicit reduction levels replace barriers.
No dot/reduction term, diagonal, sequence position, or stage is omitted or cached.

Output formats/options remain the original ones. There is no native PASS banner.
Help and malformed CLI return nonzero as in the original driver. New guards reject
empty/oversized sequences, invalid helix lengths, truncated binary parameters and
failed output writes. Signed fgetc handling, pairing-storage leaks, an unclosed
parameter file and short-helix boundary reads were repaired. Binary parameter CHK
is compared as real_t so a source-created FP32 file can be read back.

Optional `PRNA_AUDIT=file` serializes n, every defined directed V state (unpairable
entries are +Inf sentinels), W5[-1..n-1], W3[0..n], after the complete calculation.
It never substitutes for computation. `PRNA_PROGRESS=file` records every 128th
completed diagonal. Both are off by default and fail honestly on write errors.

## Numerical limitations requiring review

Explicit target-lane reduction order differs from the source CPU fallback's
sequential summation. No FP64 production workaround or tolerance change was used.
The source has no built-in numerical comparison; private checks report exactness
and the runbook's default criterion separately. No GPU runtime match is claimed.

The original recurrence itself fails independent exhaustive pair-probability
fixtures. For GGAAACCGGAAACC, with independently controlled zero stack/internal
energies, disabled dangle/coax microstates and zero hairpin energy, the complete
partition has 22 structures, but pair (2,6) is reported as 9/22 rather than 10/22.
Both this port and the original CPU fallback reproduce that error. The common
multibranch gate d > 2*LOOP_MIN+3 wrongly excludes short exterior complements.
The authorized 2026-10-19 repair permits exterior complements in the two
multibranch span guards; the interior minimum span is unchanged. Complete
noncrossing-structure enumeration now checks those cases, and an independent
positive-Boltzmann full partition model checks the reduced authentic profiles.
The original failures remain frozen. Source NaN asymmetry in free_energy_sum
is preserved; strict oracle tracing confirms that the certified profiles index
no NaN energy entries. This does not certify arbitrary invalid parameter inputs.

An independent semantic-label check also finds a source/table-version mismatch:
the canonical misc table has a boolean “terminal AU penalty applies to GU pairs”
after the AU energy. The original reader consumes `true` as zero energy, shifting
the GGG/C-hairpin fields and reading the intermolecular initiation value as the
single-C bulge bonus. Five scalar fields therefore differ from the table's labeled
physical values. This is confirmed byte-for-byte with the untouched original
parameter reader. The 490,968 array entries and all 22 special-loop entries match
their canonical data, but that does NOT certify these five scalar fields. The
reader now explicitly validates and consumes that true/false block before the
GGG energy, restoring all five labeled fields without changing the binary
parameter format. Certification concerns the canonical RNA tables, whose flag
is true. Parsing false does not claim support for a different GU-penalty policy.

The original authentic 14,825-base native invocation has a retained measured
30-second timeout and was not retried by this repair. Reduced certification
covers the twelve prior driver profiles (authentic prefixes through129 bases,
minimum ProbKnot helix1) plus21 controlled complete ensembles; it does not
certify the standard sequence or default minimum-helix3 filtering.

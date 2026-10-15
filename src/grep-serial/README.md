# Serial Thompson grep

Build with `make`, run the entire authenticated original suite with `make run`,
and run full source-body/independent accuracy with `make check`. CMake builds
`main` and `accuracy`; CTest runs the same full-corpus accuracy program.

## Authentic corpus

`testcase.tar.gz.dvc` is copied from `../grep-cuda`. Recover the original public
DVC object without writing any nonserial directory:

```
curl --fail --location --output testcase.tar.gz https://hecbench-geekdude.s3.amazonaws.com/files/md5/1b/e484e521e97149658b113eb2b3848d
echo '1be484e521e97149658b113eb2b3848d  testcase.tar.gz' | md5sum -c -
tar -xzf testcase.tar.gz
```

The 630,879-byte archive expands to four original text files, 2,456,310 bytes,
151,793 newline-terminated lines. Data remain ignored/external; no synthetic
standard input is substituted. The largest file has 119,285 lines, exceeding
the 81,920 logical lanes and exercising the original grid-stride second pass.

## Source-preserving execution

`engine.cpp` lowers the original OMP/CUDA 512 groups × 160 lanes directly.
Every group independently parses postfix and builds its own 100-slot Thompson
NFA before any lane reads it (the original publication barrier). Every lane
executes the original grid-stride assignment; each line consumes all characters,
with source byte masking, LIFO epsilon-closure order, duplicate consuming states,
and full-line acceptance, not substring grep. No standard-library regex is used
in production. No threads, authored SIMD, offload, templates, graph cache, or
omitted idle groups are introduced. Existing inline pnfa/putil are implementation
includes, not separately compiled translation units. Actual timing uses a
monotonic host clock with the original timing labels and `-t` output contract.

`runtests.sh` retains all 27 ordinary original patterns, including repeated R*,
and the separate .* pass for every file. It preserves even CUDA's extra first
ordinary diff: 55 native calls/file, 220 calls total. Original OMP omitted the
first untallied diff; this script executes the superset rather than reducing
work. Comparisons are exact complete stdout bytes against `grep -E -x` (the
same extended full-line regex semantics as the original `egrep -x`). Native,
oracle, and diff failures now propagate nonzero instead of an unconditional
successful final echo. `GREP_PROGRAM` and `GREP_LOG_DIR` change only executable
and owned log location, never arguments, patterns, corpus, or repeats.

## Explicit safety fixes and source limits

Original line counting tested the final byte after replacing newlines with NUL:
newline-terminated corpus behavior is preserved, but empty files and final
unterminated lines are fixed to the original egrep output contract. u32 offsets
and source int indexing remain; oversized/nontext NUL input is rejected. Invalid
regexes, truncated ranges/escapes, missing files and arguments fail explicitly.
Expansion preserves source syntax/encoding but fixes uninitialized tail reads,
shrinking-copy bounds, allocation growth and string termination. `\w` expands
to more than 100 states and is rejected rather than overflowing the source NFA
array; source `\w` excludes digits. `-r` is advertised but never implemented
in the original driver; it is explicitly rejected, not silently reinterpreted.
Postfix, simplified, visualization, long options, matching and timing work.

Original device closure never terminates on nullable epsilon cycles, e.g.
`(a?)*`. The scalar closure skips only a split already on its current DFS path;
ordinary source LIFO order/multiplicity remains unchanged. It does not globally
deduplicate the consuming list or change the algorithm to a generic engine.
The original 100 active-state slots remain; excessive ambiguous multiplicity
fails explicitly, not with memory corruption or a new larger-state algorithm.
Finite-language algebra and POSIX independently verify cycle fixtures; no
original GPU equivalence is claimed for its undefined/nonterminating cases.

## Accuracy evidence

`source_cpu.h` contains literal original CUDA putil/pnfa function bodies with
device qualifiers removed, separately namespaced and used only by `accuracy`.
It never invokes production functions. For all 28 pattern entries and all four
actual inputs, accuracy compares every result and every ordered active-state
count/identity/opcode at initialization and after each character. Each graph
field is compared directly; all 512 group builds and full-lane trace outputs
also carry fingerprints checked against source. Fingerprints are supplementary,
not a substitute for the direct ordered-state checks. Independent POSIX regex
acceptance checks every actual line, and an independently parsed finite-language
relation algebra verifies concatenation/union/Kleene closure on exhaustive
binary strings of length 0–8. Fixtures also cover escapes/ranges, empty input,
empty lines, missing final newline, a 100,000-byte line and 163,843 lines spanning
lane/group/grid boundaries and multiple stride passes, output guards and source
capacity rejection. Integer results/offsets/state IDs and stdout compare exactly;
no numeric tolerance or precision workaround applies.

Private logs record Make/full original native, full-corpus CMake/CTest and
unsuppressed ASan/UBSan accuracy, CLI negatives/diagnostics, source provenance,
and freeze hashes. GPU unavailable: original CUDA was audited read-only and
executed through a literal CPU adaptation; this is not a measured GPU match.

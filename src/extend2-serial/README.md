# Scalar banded affine-gap extension

`make run` executes the original 2,000 extensions, cycling the same 17 binary
inputs in `../extend2-sycl/testdata`. Their six embedded reference outputs are
checked after each computation. Input data and the native recurrence are not
replaced: query profile, affine-gap states, adaptive band pruning, z-drop,
tie rules, final scores and endpoints retain the original integer arithmetic.
Signed substitution scores are explicit through `-fsigned-char`.

The local reader retains the original binary schema, including stored results
and timing metadata. Reads execute in Release/NDEBUG builds, unlike the source
assert-wrapped reader. Malformed/truncated files, invalid alphabets, allocation
failure and integer-overflow domains are rejected. Query length1..1000000,
target length0..1000000, alphabet1..5 and safe nonnegative gap parameters bound
the source's otherwise undefined operations; authentic inputs are unchanged.
Query/target buffers are freed after every repetition. No SIMD, concurrency,
offload, new templates, cached results or work reduction is used.

The optional `EXTEND2_SERIAL_DUMP=/absolute/path` writes all six actual result
integers after each timed computation. Native source `Error:` diagnostics and
return behavior are preserved; the independent full-matrix verifier checks the
actual output artifact rather than inferring success from process status.
The kernel-only timing label explicitly names serial execution. Original
licenses remain in source; reader schema attribution is retained locally.

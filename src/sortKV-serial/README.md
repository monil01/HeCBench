# SORTKV serial source profile

Input shuffle implements NVIDIA CCCL commit
`7bf38836cc667f3ba642bdf5f2abee02f1d0128c`: fresh seed123 minstd engine,
24-round Feistel permutation and flag-compaction gather. This pins a supported
dependency profile for original unversioned Thrust calls; it does not claim
identity to a historical CUDA toolkit.

Every physical repetition reshuffles with a fresh engine. All unsigned-char,
short,int,long value families, warmup/performance calls, CLI counts and numerical
bounds remain. Sorting retains the existing serial timer placement. No GPU
performance or device execution equivalence is claimed.

Original million-key100-repeat command exceeded30seconds and remains failed.
Complete million-key dimension at one repeat plus all prior smaller profiles
pass every pre/post source and independent inverse-permutation/value check.
Pinned original dependency headers and immutable before/failure evidence are
retained in the numerical-verification checkpoint.

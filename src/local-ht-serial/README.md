# Serial local contig extension

`make run` retains the original four k-mer datasets and values21/33/55/77.
Inputs and supplied expected contigs are read from the original CUDA data
directory, never modified. Each run builds real quality-weighted k-mer votes,
selects extensions, performs left/right extension and writes actual contigs.
The shell checks exact sorted output equality; failures exit nonzero.

Only CPU C++17 containers and loops are used; no accelerator runtime, threads
or intrinsics. The deterministic serial ordering and safe parsing/overflow
handling replace GPU launch/atomic behavior. Independent declarative vote and
hand-derived assembly fixtures cover15909 checks. All52097 standard contigs
match the supplied CUDA expected results exactly. This is stored-reference
comparison, not a fresh GPU run; CUDA execution is unavailable on this host.
Detailed mapping, deviations and commands live in the per-port manifest.

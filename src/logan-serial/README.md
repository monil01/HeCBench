Plain serial CPU port of the checked-in LOGAN CUDA benchmark by A. Zeni and
G. Guidi. See LICENSE for the original copyright and redistribution terms.

Build with `make`; run the unchanged standard workload with `make run`:
`./main inputs/100k.txt 17 100 1`. The fourth argument retains the original
1..8 partition-count contract, executed sequentially; batches contain
30000 times that count. There is one alignment pass, with no repeat argument.
`make demo` uses the original 29-record example with arguments `17 21 1`.

The exact standard archive comes from the public Drive folder in the CUDA
README: https://drive.google.com/drive/folders/1IUpxTPeD4oIOtS6jhp1N9G2N2BNKgrCI
File ID: `1XSmrQZXUqXW3i1KUfAbyvBNpLkoCvf79` (`100k.tar.gz`).
`make run` retrieves it with `fetch-inputs.sh` if absent, and verifies both
archive and extracted-data SHA256 hashes. The 1.20 GB text is ignored by git.
Archive SHA256: `dd3e55867ceb454c5e2ca1264c70dc7ce71c7d95c9a96243c9f83dd4b5984fb5`.
Text SHA256: `e3f9850c4600de7cacd9df457f8f0de12bf363636a2b2552616d8c5bd8824179`.
The archive contains exactly 100000 newline-terminated input records.

All stages are retained: input splitting, complement-only `c` strand
transformation and position conversion, seeds, batching, prefix/suffix
orientation, both gapped X-drop extensions, surviving-frontier pruning,
longest-surviving endpoint selection, seed endpoint/diagonal updates, and
left + right + k-mer score output. Scores use signed 16-bit DP storage and
integer arithmetic, match +1, mismatch -1 and linear gap -1. Seed letters
are not rescored: the source adds the k-mer length unconditionally.
The CPU timing line replaces `Device only time`; it encloses both directional
extensions. Total timing includes preprocessing, batching, setup and score
printing, but excludes file loading and initial input splitting.

Two source undefined behaviors have explicit safe definitions here. Empty
segments score zero and leave the seed unchanged (CUDA returns without
writing its allocated score). DP allocations include both boundary guard
cells rather than allocating only the minimum segment length. Missing or
invalid input returns an error instead of silently timing zero alignments.
Newline counting still ignores an unterminated final record, as the source does.
Input order is deterministic and matches the original host with one OMP thread.

`make accuracy && ./accuracy` runs exhaustive short DNA, random, and analytic
tests. `./accuracy inputs/100k.txt 100` also checks the first 100 source
records, printing independent expected combined scores. `./accuracy
inputs/example.txt 29 21` checks the original demo. The oracle stores the
full coordinate DP matrix and evaluates predecessor paths without calling
the production packed-antidiagonal routine to produce expected values.
Scores, seed endpoints, and diagonal bounds require exact integer equality;
there is no widened numerical tolerance. The tiny `inputs/smoke.txt` is a
distinct boundary fixture, never a replacement for the standard input.

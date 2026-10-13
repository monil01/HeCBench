bsw serial reference
====================

Entire plain C++17 batch Smith-Waterman protein alignment, translated from
`../bsw-cuda/main.cu`, `driver.cu`, `kernel.cu` and `utils.cu`. Each pair gets
the full forward local alignment and the full reverse-prefix alignment for
start coordinates. No band, early exit, sequence reduction or score-only
shortcut is introduced. H/E/F use signed 16-bit storage and explicitly
defined two's-complement narrowing for the source's intermediate casts.
The original 24x24 BLOSUM62 matrix, 91-entry ASCII encoding behavior, gap
open -6 and gap extension -1 are retained. Scores fit 16 bits for the CUDA
1024-column valid-input contract. No source RNG is used.

The shorter sequence occupies columns; equal lengths keep reference as the
longer sequence. Forward each column retains its first strict maximum in
increasing row order. The explicit two-level 32-lane reduction preserves
the source's tie rules: equal scores prefer the smaller longer-sequence
end; ties on that coordinate follow the shuffle-tree permutation, not simply
the first column. Reverse recomputes orientation using the forward end
prefixes, retains first strict maxima in reverse row order, and prefers the
larger shorter-sequence begin on tied scores. End values are stored as
exclusive coordinates and written as end-1, as in CUDA.

CLI is `./main <reference.fasta> <query.fasta> <output>`. Each non-header line
is a separate sequence, preserving the source's line-level parsing (it does
not concatenate FASTA continuation lines). Corresponding lines are paired.
The source integer batch partition, 20000-pair threshold, last-batch
leftovers, forward-then-reverse stage ordering and diagnostic numerical
summaries are retained. GPU grid/block labels describe serial batch/column
capacity instead. The legacy Shared memory bytes value is source-equivalent
scratch-layout metadata, not a measurement of CPU allocator usage.
The steady-clock timer covers batch encoding/setup and both stages, matching
the original driver's loop timer; input-file parsing and output-file writing
are excluded. No fabricated timing or unconditional PASS is printed.

Exact standard data
-------------------

Repository `.dvc/config` documents anonymous `s3://hecbench-geekdude/` storage.
`../bsw-cuda/test-data.tar.gz.dvc` identifies MD5
`7824d0601311f608b8982692a97681fd`, size 3878803 bytes. The exact public object
was downloaded from
`https://hecbench-geekdude.s3.amazonaws.com/files/md5/78/24d0601311f608b8982692a97681fd`,
hash-verified and extracted only here. Its files have 30000 sequence pairs,
maximum reference/query lengths 1448/200, and original `result_aa` expected
score/start/end tuples. These are original inputs, not fixtures. The archive
and extracted data are ignored build assets; reproduce with
`bash fetch_standard_data.sh`. No `dvc pull` or autostaging is used.

Commands and verification
-------------------------

* `make`: host build only.
* `make run`: unchanged standard arguments
  `./main ./test-data/protein-reference.fasta ./test-data/protein-query.fasta
  test_regression_protein_out`, followed by exact `diff` against original
  `./test-data/result_aa` (all 30000 rows and all five columns).
* `make smoke`: separately named six-pair FASTA fixtures with hand-derived
  scores/coordinates; not standard validation or a replacement for data.
* `make check`: source-constant audit plus independent full-matrix oracle
  that enumerates every affine gap length in wide integers, rather than
  reusing rolling H/E/F. Tests 14785 pairs, exhaustive short strings,
  both orientations, both passes, zero-score cases, all residues, affine
  gaps and cross-warp endpoint ties. Mathematical bit-reversal tie ranks
  independently check production's explicit shuffle reduction.
* `python3 verify_cross.py`: read-only existing CUDA binary attempt with
  owned absolute fixture/output paths; exit 2 means unavailable, never pass.
  No sibling build/clean or shared verifier logs/database writes occur.

Defensive deviations: malformed CLI, missing/unwritable files, unequal or
zero pair counts, empty sequence lines, residues outside ASCII 0..90,
coordinates beyond signed-short range and column capacity beyond source
CUDA1024-lane range are rejected with nonzero status. Source could crash or
return success after these failures. Source encoding maps unrecognized
characters within ASCII0..90 to A; this behavior is retained. A zero-score
pair produces deterministic score0, begins0, ends-1, whereas the source's
zero-length reverse launch is undefined; no standard pair has this issue.

Manifests and the private checkpoint record exact commands, corrected
transcription/tie errors, measured results and unavailable CUDA comparison.

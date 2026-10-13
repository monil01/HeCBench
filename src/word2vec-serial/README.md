Plain serial CPU translation of `../word2vec-cuda/word2vec.cu` and `cbow.cu`.

`make` builds with g++. `make run` retains the original text8 arguments,
200 dimensions, window 8, 25 negative samples, sample 1e-4, 20 corpus
partitions, binary output and 15 iterations. `-threads` retains corpus
partitioning and per-partition seed, but partitions execute sequentially.

The program retains vocabulary tokenization/hash/sorting/pruning, optional
vocabulary save/read, Huffman construction, 32-element row padding,
seed-1 affine vector initialization, the 100-million-entry frequency^0.75
unigram table, subsampling, learning-rate schedule, six-sentence batches,
random window shortening, negative sampling, context backpropagation,
binary/text vectors, and ten-iteration spherical K-means classes.

As in this benchmark's CUDA kernel, training is CBOW with negative sampling.
`-hs` and `-cbow` do not select additional training kernels: `-cbow` affects
the default alpha only. Incomplete 1024-word sentences are dropped in the
original loader and remain dropped here. No additional algorithms or tail
updates are invented. Row padding is not used by any computation/output.

CUDA writes shared weights and batch buffers without synchronization across
positions/host threads. Exact concurrent output is therefore nondeterministic.
This serial reference processes corpus partitions in ascending order and,
within a batch, positions in ascending order with sentence index innermost.
It uses the source's 128-lane reduction tree as ordinary float loops.
The window/negative RNG persists by position and uses srand(123)/rand(),
matching the source (rand() remains platform-dependent).

Timing matches the source: the steady-clock start follows all initialization;
the existing Alpha/Progress/Words/thread/sec line includes only training.
No final standalone timing or PASS label is added; the source has neither.
The historical throughput label is kept for output compatibility.

Repairs to undefined/error cases: default size 100 now has padding 128 even
without `-size`; sentence alpha uses a separate float array rather than int
type-punning; no-op buffers are zero initialized; singleton vocabularies are
rejected; the unigram terminal index is clamped before dereference; invalid
dimensions and malformed read-vocab counts are rejected; allocated vocabulary
and vector memory is released. These do not change the valid standard math.

Exact corpus: https://mattmahoney.net/dc/text8.zip, documented at
https://mattmahoney.net/dc/textdata.html. Uncompressed text8 is 100,000,000
bytes with published MD5 `3bea1919949baf155f99411df5fada7e`.
No checked-in word2vec DVC pointer exists. Dataset and generated outputs are
ignored and must not be committed. `smoke-corpus.txt` is synthetic, explicitly
separate from the unchanged standard dataset.

Independent accuracy: compile `accuracy.cpp` separately, then run it. It
calls TrainCPU once and checks both weight matrices and final RNG states
against a direct double-precision mathematical oracle with different context
traversal and dot products. `check_smoke.py` checks vocabulary counts,
closed-form LCG initialization, binary framing/finite/trained values and
independent spherical K-means assignments after the documented smoke runs.
Tolerance is `1e-3 * max(1, abs(expected))`; it is never widened.

CUDA/OMP execution comparison is unavailable here: no OMP implementation,
nvcc or NVIDIA device. Original accelerator files remain read-only.

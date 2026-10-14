# Serial t-SNE

`make && make run` uses the original command line: 60,000 points, dimension
50 (printed metadata), 32 neighbors, perplexity 50, learning rate 200,
exaggeration 12, Gaussian initialization, and 1,000 iterations. There is no
outer repeat loop. The parser and host Options are retained from CUDA.
As in CUDA, the data-selection, filename, device, magnitude and visualization
options do not select another computational path. Uniform initialization
is rejected. Output defaults to `tsne_mnist_output.txt`, including when the
command-line dump flag is false; `--dump` selects `dump_ys.txt`.

The source uses precomputed MNIST nearest-neighbor indices and distances,
not newly generated simulated data. This port reads `./data/` when present
(for explicitly isolated smoke fixtures), otherwise the checked-in
`../tsne-cuda/data/`. These original data files are read-only and unchanged.
No data download or replacement is needed. Initial points come directly
from `points.txt`; the recorded Options seed is 123 but is unused by this
file-based initialization. All numerical production arrays, sums, and DFT
operations remain float32; timing uses double.

The implementation preserves max-absolute distance normalization, all 200
perplexity-search rounds when the default perplexity cannot be reached,
neighbor-list symmetrization, four charges, 130 boxes per dimension, three
Lagrange nodes per box, charge scatter, padded 780-by-780 direct DFTs,
packed half-spectrum multiplication and inversion, potential gather,
repulsive normalization minus self terms, attractive forces, adaptive gains,
momentum and exaggeration transition at step 250, and gradient norm/output.
Twiddles are cached with the original float angle formula; sums remain in
the original inner-loop order. Scalar charge accumulation replaces atomic
updates. The resulting deterministic reduction order differs from GPU
scheduling. There is no centering stage in the CUDA source.

One important source quirk is intentionally retained: its broadcast helper
always dispatches the column operation, ignoring the requested axis. Thus
probabilities are divided by `row_sum[neighbor_slot] (one of the first 32 row sums, not the neighbor point ID)`, not their own row
sum. The SYCL source also confirms this behavior. The kernel's zero first
row/column and packed DFT layouts are preserved. This port does not replace
the benchmark with idealized or pairwise-only t-SNE.

Whole-calculation timing subtracts the same distance/index loading, initial
coordinate loading and final dump I/O regions as CUDA. Unlike the original
unsafe EOF loop, initialization is bounds checked and requires exactly
2*N values. Missing/short/invalid input causes an exception instead of
continuing with invalid memory. The original driver's exception label and
return behavior are retained.

Verification:

- `make accuracy && ./accuracy`: analytic closed-form probabilities and
  dense convolution, force, symmetrization and integration oracles, default
  tolerance `1e-3*max(1,abs(expected))`; no production routine computes its
  own expected values.
- `./main --num-steps 1`: complete smoke with original 60,000-point data and
  original 130-box grid; distinct from the standard 1,000-step run.
- `python3 check_first_step.py`: independent real-data output check after
  that one-step run. Default probability weights have a closed form because
  perplexity 50 exceeds 31 non-self neighbors. Repulsion uses point moments
  and Cauchy-series remainder bounds rather than interpolation or DFTs.
- ASan/UBSan builds of both accuracy and the complete driver are recorded
  in `.porting-state/porting_logs/tsne-serial/`.

The standard no-argument run is deliberately unchanged. A 300-second timed
attempt is documented as a runtime deferral; all stages are implemented.
CUDA/OMP execution comparison is unavailable on this host. Read-only source
comparison and independent host mathematical checks are the available evidence.

## Completed full-standard validation

The original 1,000-step standard run completed with exit 0 in 8539.17 computation seconds. Fresh output has 60,000 rows and 120,000 finite coordinates; all 100 progress markers, source identities and completion metadata pass. Independent first-step and small/post-transition mathematical checks pass, not an independent full-trajectory or GPU comparison.
Earlier bounded timeouts and runtime estimates above are historical; they no longer indicate pending standard validation.

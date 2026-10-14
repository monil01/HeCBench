# Scalar Gaussian-mixture clustering

The original `make run` starts 500 clusters, executes the complete source
E/M updates, exhaustive merge scoring and order selection, and writes results
in a private run directory. FP32 lane partials and barrier-separated XOR
reductions are explicit scalar loops. Source MIN_ITERS/MAX_ITERS, convergence,
full covariance/inverse calculations and host merge arithmetic are retained.
No SIMD, threads, offload, generic replacement EM implementation or cached steps.

The original authenticated input is the `data` payload in the archive described
by `data.tar.gz.dvc`: archive MD5 `f227abe5ad6e76024caac8ec8fa5c5fa`, 6,282 bytes.
Place the extracted payload at `src/gmm-serial/data`; its SHA256 is
`c8335fad45abd52adced2bb2e35078cb3666e8634a5431c82dd39e1295c38198`.
Large/generated input and result artifacts are not part of source commits.
The source treats the first numeric line as a header, then truncates 999 rows
to 992 aligned events. This source input convention is preserved, not a reduced
replacement workload. Final original result has three clusters.

All 3,018 raw final fields pass the original per-array absolute-or-relative
tolerances against the source CPU implementation. An additional finite check
prevents NaN-blind acceptance. Independent checks cover moments, likelihood,
matrix inverses, merge geometry, reductions and all 992 saved posterior rows.
Saved-output verification is limited by six-decimal output precision; no claim
of a globally optimal mixture or independent raw final-parameter proof is made.
The source host inverse's `log10` convention and native cluster-order selection
are retained. No GPU numerical-match claim is made.

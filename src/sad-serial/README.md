# Serial SAD

`make run` uses the original authenticated coins.bmp/coin.bmp images and100
repetitions. Their decoder and inputs come from the primary data.tar.gz.dvc
archive (MD5 8e70751dd405b713f2b7dad2fec7a27b). BMP decoding uses the original
bitmap_image.hpp; existing P6 inputs and explicit `selftest REPEAT` remain
additional cases. Synthetic selftests are not the original image workload.

The original arithmetic is retained: the SAD array has
(H-KH+1)*(W-KW+1) entries, indexed as a flat prefix with the FULL main-image
row stride and clipped right-edge overlap. Normalization is FP32 by the full
template area and truncation to int. Minimum starts at20; occurrences count
exact equality to that capped minimum. This is the primary operation, with
no replacement by a conventional valid-window image traversal.

All requested repeats physically recompute every image position. Verification
captures every returned array and scalar, independently parses original BMP
pixels, and compares a literal original CPU implementation and integer L1
mathematics. GPU launch barriers/scheduling and timing equivalence are outside
the CPU proof. Original100-repeat completion is subject to the30second cap;
meaningful reduced authentic repetitions are used when required.

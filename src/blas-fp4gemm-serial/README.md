# Serial FP4 matrix multiplication

The driver performs the primary six matrix shapes with packed E2M1 operands,
UE4M3 block scales (one per16 K elements), FP32 sums and two-byte BF16 outputs.
Each call computes all M*N destinations through every K operand. One warmup
and every requested timed repeat execute the complete operation. Original
constant inputs, alpha1/beta0, output column-major layout and 1e-2 relative
reference bound are retained. Verification reads actual complete outputs and
rejects nonfinite values. The former scalar-only placeholder is removed.

The CPU scale arrays represent logical row/block indices as documented in the
primary matrix equation; no GPU scale-swizzle ABI or cuBLAS instruction ordering
is claimed. All original native products/sums are exact integers in FP32.
Supplemental nonuniform finite dyadic cases have exact FP32 sums and separately
test BF16 rounding. Arbitrary input rounding/order is outside that proof.
Full original-size repeat1 exceeds the30second verification budget; reduced
dimension-only six-shape profiles retain every physical operation and output.

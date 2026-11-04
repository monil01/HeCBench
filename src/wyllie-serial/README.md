# Wyllie list ranking

Original LP64 signed packed nodes retain successor in the upper32 bits and
rank in the lower32. Initialization uses representable multiplication and
addition, avoiding the undefined negative signed shift for NIL=-1. All other
pointer jumping, random input generation, resets and repeats are retained.

Numerical evidence covers final ranks and every packed result after each
warmup/repeat, with independent seeded input generation and graph distances.
The private primary CPU projection applies the same packing correction.
CUDA divergent barriers/concurrent scheduling are outside this CPU proof.

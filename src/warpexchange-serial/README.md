# Serial warp exchange

Each 128-item warp tile transposes the four items held by each of 32 lanes.
For destination `d`, the source index is
`128*(d/128) + 32*(d%4) + (d%128)/4`, using integer division.

The authorized serial convention assigns zero when that source is outside the
logical input. Every valid destination is assigned on every repetition. Original
CUDA partial-warp registers have undefined values; their historical results do
not define a numerical reference. No original GPU execution identity is claimed.

The original input sequence, integer types, permutation, repetition count and
timer remain. The inherited native check automatically prints PASS for partial
tiles; independent complete output comparisons are required to verify them.
Private source projections use the original load/exchange/store phases with
explicit zero initialization and legal physical padding. Numerical acceptance
requires exact comparisons of every logical input/output and padding value.

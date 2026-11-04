# Serial NTT third stage

This port executes the original `intt_3_64k_modcrt` stage, with65536 inputs,
128teams,64lanes, seed123 libc RNG and an explicit repetition argument.
Original CUDA/OMP Make commands use100000repetitions; the serial Make recipe
uses1. This stage is4096 length16 field transforms, scaled by inverse65536
and projected to low32bits in frequency-major order. It is not a complete
65536-point inverse transform.

The serial-local copy of the original Goldilocks field header corrects two
missing high-word borrows in96/128-bit reduction, canonicalizes equality with
P, and assembles32-bit words by value instead of pointer punning. All original
field types, butterfly/stage expressions, RNG and loop counts remain unchanged.
Original nonserial sources are retained. Numerical acceptance is exact modular
integer equality, without floating tolerance.

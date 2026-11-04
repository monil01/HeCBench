# Serial Rotary

The port retains the original four FP32 operand arrays and two FP32 output
arrays. Seed12345, normal-distribution draw order,128rotary dimensions and
phase preparation are unchanged. Inputs are prepared once before the timer;
only the requested repetitions of the two-output rotation kernel are timed.

Every stored output is checked at the original absolute1e-3 bound. Outputs
are compared using the specified precomputed FP32 phase operands; ideal
higher-precision phase geometry is a separate diagnostic. The original
default token count and CLI repetition argument remain unchanged. Reduced
verification profiles use declared private token-dimension copies of both
native and original-source models; no full-default performance claim is made.

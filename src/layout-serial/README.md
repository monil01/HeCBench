# Serial Layout sums

The original fixed4096x4096 input, AoS/SoA layouts, repetitions and int32
input/output types are retained. Both original kernels specify unsigned32
accumulation, so their sum is interpreted modulo2^32 and stored with its
32-bit pattern. Input values themselves fit signed int32.

The CPU reference now accumulates in unsigned int and copies the resulting
bits into its existing int reference array. This removes inherited signed
overflow while preserving the declared output, all loop counts and exact
integer acceptance. Original nonserial files and old UBSan evidence remain
unchanged. No full1000-repetition timing claim is made by reduced verification.

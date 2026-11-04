# Serial grouped GEMM

Usage: `./main [repeat] [num_experts] [hidden(K)] [inter(N)] [avg_tokens]`.

The active original workload stores A, B and C as binary16 and computes in
FP32. This port uses two-byte `_Float16` storage and a complete scalar FP32
dot product for every column-major output. All30 original warmups and every
requested repetition execute. It preserves the original drand48 routing and
input initialization. The original unquantized FP32 host reference and its
FP16 absolute tolerance1.0 determine native acceptance.

The scalar CPU reduction is a serial implementation of that numerical
contract. It does not reproduce a vendor GPU reduction order or performance.
The full original large matrix profiles exceed the bounded verification
budget; reduced dimensions retain complete matrices and physical repetitions.

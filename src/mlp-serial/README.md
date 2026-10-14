# Serial MLP

FP32 column-major W-transpose/input contractions, followed by source-order
bias and optional ReLU at every layer. Initialization retains the source
default_random_engine seed123 and input/weight/bias sequence. `make run`
executes all four original3/128/784/512/10 flag combinations, each with300
warmups and100 timed forwards. Shapes/repeats are not reduced.

Each output is checked independently using double k-major matrix contractions
and separate epilogues; production remains float. The absolute1e-2 threshold
is the actual CUDA source self-check tolerance. Previous serial1e-5 comparisons
were circular repeated-production checks, not independent accuracy evidence.
No GPU instruction parity is claimed for scalar FP32 versus CUBLAS32F reduction.

`make check` verifies exact hand-derived multilayer/bias/ReLU answers and
NaN rejection. Host CMake, all original native cases and ASan/UBSan pass.
Failure guards emit diagnostics and return nonzero. Numerical references do
not call the production forward function to generate expected outputs.

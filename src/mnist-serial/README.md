MNIST serial reference
=====================

Build with `make`. The unchanged standard command is `./main ./data 2`:
two passes over all 60000 training images, then all 10000 test images.
The CLI is `<data directory> <iterations>`. Zero iterations skips training;
negative iterations trains until mean error falls below source threshold .01.
The source has no PASS accuracy gate: it reports actual epoch errors and test
misclassification percentage. This port does not manufacture a success label.

Full original data
------------------

The exact repository archive is identified by ../mnist-cuda/data.zip.dvc:
MD5 `53c5aacb1b0e259154ef170e15bedab8`, size 11595448 bytes. The public remote
is s3://hecbench-geekdude/ from the repository .dvc/config. Restore directly
without invoking DVC's global/autostage workflow:

    curl --fail --location https://hecbench-geekdude.s3.amazonaws.com/files/md5/53/c5aacb1b0e259154ef170e15bedab8 -o data.zip
    md5sum data.zip
    unzip data.zip

The archive checksum/size and ZIP CRCs were verified before/after extracting.
Its data/ directory contains the exact standard train-images.idx3-ubyte,
train-labels.idx1-ubyte, t10k-images.idx3-ubyte and t10k-labels.idx1-ubyte files.
Data/archive and synthetic fixtures are ignored so coordinator does not stage
large inputs. No credentials, global DVC configuration or other source paths
are modified. The standard loader reads big-endian IDX headers, enforces 28x28,
keeps double byte/255.0 normalization, then casts each input to float for CNN.

Complete computation and initialization
--------------------------------------

The network is the source's six 5x5 valid convolutions (24x24), sigmoid,
trainable shared 4x4 stride-4 subsampling (six 6x6 maps), sigmoid, and fully
connected 216-to-10 layer with independent sigmoids. It is not max pooling or
softmax. Every forward/backward kernel, bias and weight update is retained.
Output preactivation errors are target-output, without another output sigmoid
derivative. Subsampling weight gradients are summed; its shared bias gradient
is divided by 216. Convolution weight/bias gradients are divided by 576.
Learning rate remains float .1; training uses original sample order and
reports average Euclidean output error. Classification takes the first maximum.

Important source ordering: all four static Layers initialize before main's
srand(123), using C rand's default seed 1. The port retains static construction,
draws each bias before that neuron's weights in original layer order, then
calls srand(123) in main. Tests compare all 2343 actual constructor draws.
Moving srand(123) before network construction would change the source network.

All network state and arithmetic remain float32. The full CUDA kernel bodies
are mechanically translated to ordinary complete loops, replacing atomics
with ascending flattened-index += updates. This deterministic accumulation
order may differ from GPU atomic arrival/FMA/libm behavior; no bit-identical
GPU result is claimed. Kernel bias/update ordering is retained, with weights
updated only after all gradients are computed. No GPU runtime, concurrency,
OpenMP, vendor BLAS or explicit SIMD is used.

Steady-clock timing covers full learning and testing (including original
progress/error output), excluding dataset loading and pre-main initialization.
The exact `Total time (learn + test) ... secs` label matches metadata regex.
Input error handling also rejects empty/truncated data and invalid labels,
instead of using uninitialized records. Valid original data behavior is intact.

Independent and separate smoke validation
----------------------------------------

`make check` compares every forward preactivation/output, every backward
preactivation/weight-gradient family and all final weights/biases against
an independently written nested-loop double CNN oracle. It also checks
finite-difference derivatives of a separate binary cross-entropy loss for
all six weight/bias families, applying source 576/216 gradient normalizations.
These tests use absolute 2e-5 bounds for oracle comparisons and 2e-4 for
selected finite differences (double step 1e-4). Analytical zero-network
activations, classification ties, exact first updates and loader normalization/
truncation behavior are independently checked; expected results do not call
the production kernels a second time.

`make smoke` generates a clearly named smoke-fixture/ with four synthetic
training/two test IDX images and runs one epoch. The fixture is never copied
into data/ or substituted for the standard archive. Its measured error rate
is reported even when poor. A smoke run does not prove original full training.

benchmarks.yaml supplies only ["2"] despite the source requiring both path
and iterations. Use unchanged `make run` or explicit `--args './data 2'` in
external verification; do not change standard args or global metadata here.
See private manifest/checkpoint for full original-run metrics and accurate
GPU availability. Existing CUDA binary/toolchain absence is not a GPU pass.

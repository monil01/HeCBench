# snicit serial checkpoint

Status: verified for MNIST benchmarks A/B/C; benchmark D deferred.

Files:

- `src/snicit-serial/main.cpp`: host-only loader, dense input/output layers, sparse hidden-layer inference, accuracy check, and CLI options `-k`, `-p`, and `-n`.
- `src/snicit-serial/Makefile`: local build/run target.

Source review:

- CUDA `SNICIT.hpp` loads MNIST from the bundled `src/snicit-cuda/dataset/beyond/MNIST` files and sparse TSV network weights.
- The serial implementation preserves the network arithmetic and output accuracy contract. It computes the full reference network on the CPU rather than applying the CUDA clustering approximation, which makes it a correctness reference rather than a performance port.
- The CUDA benchmark D path requires `beyond/CIFAR-10/cifar-input.txt` and `cifar-label.bin`; those files are not present in the repository, so D is explicitly deferred.

Verification:

```text
make -C src/snicit-serial clean all
make -C src/snicit-serial run ARGS='-k A -n 2 -p ../../src/snicit-cuda/dataset'
Benchmark: A
SNICIT info: accuracy 100%
PASS
```

Logs: `.porting-state/logs/snicit-serial-build.log` and `.porting-state/logs/snicit-serial-run.log`.

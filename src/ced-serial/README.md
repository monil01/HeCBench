ced serial reference
====================

`make` builds with a host C++ compiler only. `make run` retains the original
`./main -a 0`: 10 warmup plus 100 repetition frames from input/peppa/, verified
against output/peppa/. `make smoke` processes original frame zero only.
`make check` compares every stage and full pipeline on all 110 original frames
against the original CPU source with its thread wrappers removed, and also
runs analytical tests. `make fixtures` runs only separate synthetic in-memory
analytical tests; these are never a replacement for standard input.

The original dataset is the frames.tar.gz DVC object documented by the source
README, frames.tar.gz.dvc and repository .dvc/config. Retrieve it into this
directory using:

    curl -fL https://hecbench-geekdude.s3.amazonaws.com/files/md5/5d/1b31908060b9e3d5b804536ae30b1a -o frames.tar.gz
    python3 extract_data.py

extract_data.py requires exact size 9969564 and MD5
5d1b31908060b9e3d5b804536ae30b1a, rejects traversal, links, special files,
duplicates, unexpected roots and overwrites, then safely extracts input/output
only. Archive SHA256:
e1be3549d8ee8b6db1e686ce11709f041287dd360011e4c05e6439581fca0fdf.
There are exactly 110 input and 110 output files. All inputs are 354x626 bytes
stored as decimal text, prefixed by dimensions; comparison files have no
dimension header. Archive and extracted data are ignored generated artifacts.

pipeline.h translates Gaussian, Sobel magnitude/orientation, nonmaximum
suppression and hysteresis. Gaussian uses an integer accumulator and float
weights, truncating after each addition (constant 255 becomes 247). Sobel uses
float gradients, hypot/atan2/fmod, source pi and exact angle cutoffs. Magnitudes
truncate and saturate to bytes. Equal neighbors suppress a pixel; the source
"hysteresis" is a simple threshold at the midpoint of 10 and 70, without edge
tracing. No stage is substituted with a different Canny algorithm.

The partition CLI is retained: -a selects GPU-style versus CPU-style frame
coverage; every frame executes serially. Static GPU suffix frames precede CPU
prefix frames, matching the source proxy. Dynamic -a outside [0,1] processes
all frames with GPU-style coverage, because the original single proxy exhausts
its dynamic worklist there. -i controls floor-divided CUDA coverage; -t and -d
are compatibility options and create no threads/devices. CPU-only -a 1 -i 0
and GPU-only -a 0 -t 0 are supported. -d was in the source getopt string but
missing its switch case; it is accepted as a no-op here. -x is rejected, matching
the source's default OPENCV=no build. Paths remain folder prefixes: include
the final slash, as in the original CLI.

Real steady-clock timing includes frame copies and all four stages for all
warmup/repetition frames, excluding allocation, file I/O and verification.
Despite its help text, the original host times both warmup and repetition
frames together; this behavior is preserved. Output remains Total time ...
secs and PASS, with source failure details and explicit FAIL/nonzero exit.

The source intermediate allocations leave outer/uncovered bytes undefined.
This port initializes them to zero; input borders stay unchanged. The source
verifier excludes r<=3, c<=3, r>=rows-32 and c>=cols-32. Its exact mismatch
ratio is retained: float(errors)/float(rows*cols*num_frames) >= 1e-6 fails.
On the original standard all 20,638,200 checked pixels match exactly, so no
tolerance allowance is consumed. Malformed/truncated data, inconsistent frame
dimensions and an empty verification region fail; input scanning uses a real
integer temporary rather than the source's four-byte write into a byte array.

reference_cpu.cpp keeps the original source's arithmetic and loop bodies.
Only headers/thread wrappers are removed, lambdas are called synchronously,
and snapshots added after Gaussian/Sobel/nonmaximum stages. Oracle execution
uses one worker iteration, with no concurrency. All intermediate bytes,
orientation bytes and final output are checked exactly; there is no numerical
tolerance in the source comparison. Analytical fixtures separately cover
Gaussian truncation, positive/negative Sobel angles, all four nonmax directions,
ties/default direction, every threshold magnitude and floor grid coverage.

The existing CUDA binary was attempted read-only, using this directory's exact
dataset. It produced 1,447,472 errors and no PASS; nvcc, libcuda.so.1 and NVIDIA
device nodes are absent, so this is an unavailable GPU comparison, not a valid
numerical result. The source ignores CUDA errors. Repository verify_coverage.py
cleans/rebuilds existing ports, so it was not used under the read-only scope.
Actual GPU comparison remains deferred to a CUDA-capable host.

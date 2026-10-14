# HEARTWALL plain-host repair

Build with make or standalone CMake/g++. make run preserves the checked-in
OMP/CUDA standard ./main 104. The assignment also requested ./main 20; both
complete counts were validated, never substituted for one another.
Run from this directory. The only CLI argument is the nonnegative number of
frames, at most the AVI frame count. Zero remains a source-valid boundary case,
not a benchmark standard.

Original cwd inputs are ../data/heartwall/test.avi and input.txt. If absent,
only these hardcoded inputs fall back to owned ignored data/test.avi and
data/input.txt. Existing source data is read-only. No reference directories are
written. result.txt retains the original all-frame/all-point motion format.

Authentic primary data: src/data/heartwall/heartwall.tar.bz.dvc, archive
13133765bytes, MD5 f247f879ea9b4f47729e15a959ea117d, configured anonymous remote
https://hecbench-geekdude.s3.amazonaws.com/files/md5/f2/47f879ea9b4f47729e15a959ea117d
Recover into owned ignored data/, verify MD5, extract only input.txt/test.avi.
SHA256:

    test.avi  2820f9e18d68a9b49897b240a812fc5248a5ceda2b32f2decea16e01f5d8b5c9
    input.txt 5bbb1b4df02a56dd8903c91142933181483e4d3c39578b2cbca50c99ed7cea74

Full source algorithm retained:104 genuine frames,20endo+31epi points, FP32
51x51 templates/81x81 ROIs/131x131 full convolutions, padded column/row cumulative
sums and selections, squared sums, source NCC normalizers, one-hot motion mask,
10x10 mask convolution, absolute strict-first max search, point motion output,
and source FP32 alpha0.87 template/anchor update every10frames.
No generated input, generic tracker, expected-as-production, omitted cells,
cached convolution, SIMD/thread/offload or authored templates.

37 original barrier-separated bodies execute all256 logical lanes as plain
loops; lane-private state remains private. Source body arithmetic/control tokens
are mechanically proven unchanged after state-prefix removal. Logical lane1
still computes the squared-template total. Both all-point categories execute.
Full convolution is performed even outside the motion mask. Source zero-variance
IEEE NaNs and strict comparisons are preserved, not replaced by zero shortcuts.
Source N-1/population-variance normalization is intentionally NOT replaced with
another textbook NCC formula. No production FP32-to-double workaround or
tolerance widening. Contraction/vectorization disabled; no fast math.

Default native output matches original Make DEBUG=no/DUMP=yes: actual point
trajectories, progress and genuine timings. Misleading GPU timing labels now
say SERIAL. Historical kernel_gpu_wrapper name is internal only. Debug-only
TEST_CHECKSUM print code is not used as a verifier (source denomT[i] checksum
has an out-of-bounds index). Original code has no PASS/self-check.

Missing C helper/wrapper linkage restored coherently. Driver validates CLI,
parameters/ROI/video index payload and output failures; closes AVI handles.
AVI error handling no longer returns a freed pointer; little-endian byte shifts
are unsigned. One owned legacy source was encoding-only normalized from Latin-1
to UTF-8 so it could be patched. Decoder nonconverted-buffer lifetime fixed.
Native video contract is the original indexed raw grayscale AVI and unscaled,
uncropped, flipped column-major conversion, not arbitrary codec support.

Private evidence: full104 Make/CMake/source-CPU trajectories byte-identical,
independent all104frame/all51point audit checks10608 motion integers,184416phase
checks,3072809466exact FP32 cells,90146733convolution cells,50758656decoded
pixels and561template inits/updates. Requested20 native/CMake/strictSAN match;
20-frame exact audit checks all2040 motion integers/all stages, including update.
25known source argmax/tie/NaN/first/last/131/257lane-tail fixtures plus decode/
normalization identities and18native/SANfailure guards pass. Sanitizer full
sequence scope is20frames, NOT claimed104. GPU runtime unavailable: source audit
only, no GPU numerical-match claim. Coordinator reviews/stages/commits.

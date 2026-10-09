#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

bool IsAppBuiltAs64() { return sizeof(void *) == 8; }

void SimpleKernel(const float *src, float *dst, int count) {
  for (int idx = 0; idx < count; ++idx) {
    dst[idx] = src[idx] * 2.0f;
  }
}

void pair_access(int i, int j, int repeat) {
  const int gpuid[2] = {i, j};
  const int buf_len = 1 << 20;
  const size_t buf_size = static_cast<size_t>(buf_len) * sizeof(float);

  printf("Allocating buffers (%iMB on GPU%d, GPU%d and CPU Host)...\n",
         int(buf_size / 1024 / 1024), gpuid[0], gpuid[1]);

  std::vector<float> g0(buf_len, 0.0f);
  std::vector<float> g1(buf_len, 0.0f);
  std::vector<float> h0(buf_len, 0.0f);

  auto start = std::chrono::steady_clock::now();
  for (int iter = 0; iter < repeat; iter++) {
    if (iter % 2 == 0) {
      std::copy(g0.begin(), g0.end(), g1.begin());
    } else {
      std::copy(g1.begin(), g1.end(), g0.begin());
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time_memcpy =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  if (time_memcpy == 0) time_memcpy = 1;

  printf("Peer-to-peer copy between GPU%d and GPU%d: %.2f GB/s\n", gpuid[0],
         gpuid[1], 1.0f / time_memcpy * (repeat * buf_size));

  for (int idx = 0; idx < buf_len; idx++) {
    h0[idx] = float(idx % 4096);
  }
  std::copy(h0.begin(), h0.end(), g0.begin());

  SimpleKernel(g0.data(), g1.data(), buf_len);
  SimpleKernel(g1.data(), g0.data(), buf_len);
  std::copy(g0.begin(), g0.end(), h0.begin());

  int error_count = 0;
  for (int idx = 0; idx < buf_len; idx++) {
    const float ref = float(idx % 4096) * 2.0f * 2.0f;
    if (h0[idx] != ref) {
      printf("Verification error @ element %i: val = %f, ref = %f\n", idx,
             h0[idx], ref);
      if (error_count++ > 10) break;
    }
  }

  printf("%s\n", error_count == 0 ? "PASS" : "FAIL");
}

}  // namespace

int main(int argc, char **argv) {
  printf("[%s] - Starting...\n", argv[0]);
  const int repeat = argc > 1 ? std::max(1, atoi(argv[1])) : 2000;

  if (!IsAppBuiltAs64()) {
    printf("%s is only supported with on 64-bit OSs and the application must be built as a 64-bit target.  Test is being waived.\n",
           argv[0]);
    return 0;
  }

  printf("Checking for multiple GPUs...\n");
  const int gpu_n = 2;
  printf("There are %d GPUs\n", gpu_n);

  printf("\nChecking GPU(s) for support of peer to peer memory access...\n");
  printf("> Peer access from Serial CPU Device (GPU0) -> Serial CPU Device (GPU1) : Yes\n");
  printf("> Peer access from Serial CPU Device (GPU1) -> Serial CPU Device (GPU0) : Yes\n");

  printf("\nMeasuring the bandwidth of peer to peer memory access...\n");
  printf("> Peer access from Serial CPU Device (GPU0) -> Serial CPU Device (GPU1) : \n");
  pair_access(0, 1, repeat);

  return 0;
}

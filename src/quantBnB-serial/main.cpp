#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "code.h"

template <int STOCHASTIC>
static uint8_t dQuantize(float* smem_code, float random_value, float x) {
  int pivot = 127;
  int upper_pivot = 255;
  int lower_pivot = 0;
  float lower = -1.0f;
  float upper = 1.0f;
  float val = smem_code[pivot];

  for (int i = 64; i > 0; i >>= 1) {
    if (x > val) {
      lower_pivot = pivot;
      lower = val;
      pivot += i;
    } else {
      upper_pivot = pivot;
      upper = val;
      pivot -= i;
    }
    val = smem_code[pivot];
  }

  if (upper_pivot == 255) {
    upper = smem_code[upper_pivot];
  }
  if (lower_pivot == 0) {
    lower = smem_code[lower_pivot];
  }

  if (!STOCHASTIC) {
    if (x > val) {
      const float midpoint = (upper + val) * 0.5f;
      return x > midpoint ? static_cast<uint8_t>(upper_pivot) : static_cast<uint8_t>(pivot);
    }
    const float midpoint = (lower + val) * 0.5f;
    return x < midpoint ? static_cast<uint8_t>(lower_pivot) : static_cast<uint8_t>(pivot);
  }

  if (x > val) {
    const float dist_to_upper = std::fabs(upper - x);
    const float dist_full = upper - val;
    return random_value >= dist_to_upper / dist_full
               ? static_cast<uint8_t>(upper_pivot)
               : static_cast<uint8_t>(pivot);
  }

  const float dist_to_lower = std::fabs(lower - x);
  const float dist_full = val - lower;
  return random_value >= dist_to_lower / dist_full
             ? static_cast<uint8_t>(lower_pivot)
             : static_cast<uint8_t>(pivot);
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const size_t n = static_cast<size_t>(std::atol(argv[1]));
  const int repeat = std::atoi(argv[2]);
  const size_t a_size = n * sizeof(float);
  const size_t out_size = n * sizeof(uint8_t);

  float* a = static_cast<float*>(std::malloc(a_size));
  uint8_t* out = static_cast<uint8_t*>(std::malloc(out_size));
  uint8_t* ref = static_cast<uint8_t*>(std::malloc(out_size));
  if (!a || !out || !ref) {
    std::fprintf(stderr, "Allocation failed\n");
    return 1;
  }

  std::mt19937 gen{19937};
  std::normal_distribution<float> dist{0.0f, 1.0f};
  for (size_t i = 0; i < n; i++) {
    a[i] = dist(gen);
    ref[i] = dQuantize<0>(code, 0.0f, a[i]);
  }

  const int block_size = 256;
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    for (size_t i = 0; i < n; i++) {
      out[i] = dQuantize<0>(code, 0.0f, a[i]);
    }
  }
  auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  std::printf("Average execution time of kQuantize kernel with block size %d: %f (us)\n",
              block_size, (time * 1e-3f) / repeat);
  std::printf("%s\n", std::memcmp(out, ref, out_size) ? "FAIL" : "PASS");

  const int status = std::memcmp(out, ref, out_size) ? 2 : 0;
  std::free(a);
  std::free(out);
  std::free(ref);
  return status;
}

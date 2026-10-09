#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

long clock_block(long clock_count) {
  long clock_offset = 0;
  for (long i = 0; i < clock_count; ++i) {
    clock_offset += i % 3;
  }
  return clock_offset;
}

long reduce_sum(const std::vector<long>& clocks) {
  long total = 0;
  for (long value : clocks) {
    total += value;
  }
  return total;
}

long pattern_sum(long count) {
  const long groups = count / 3;
  const long rem = count % 3;
  return groups * 3 + (rem == 2 ? 1 : 0);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("Usage: %s <number of concurrent kernels>\n", argv[0]);
    return 1;
  }

  const int nkernels = std::atoi(argv[1]);
  if (nkernels < 1) {
    std::printf("Usage: %s <number of concurrent kernels>\n", argv[0]);
    return 1;
  }

  constexpr float kernel_time = 20.0f;
  constexpr long emulated_clock_rate_khz = 1500000L;
  const long time_clocks =
      static_cast<long>(kernel_time * emulated_clock_rate_khz);

  std::printf("[%s] - Starting...\n", argv[0]);
  std::printf("time clocks = %ld\n", time_clocks);

  std::vector<long> clocks(static_cast<std::size_t>(nkernels));
  const auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < nkernels; ++i) {
    clocks[static_cast<std::size_t>(i)] = clock_block(time_clocks);
  }
  clocks[0] = reduce_sum(clocks);

  const auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Measured time for sample = %.3fs\n", time * 1e-9);

  const long expected = static_cast<long>(nkernels) * pattern_sum(time_clocks);
  std::printf("%s\n", clocks[0] == expected ? "PASS" : "FAIL");

  return clocks[0] == expected ? 0 : 2;
}

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "philox.hpp"

template <int VEC>
static void fused_dropout_cpu(const std::vector<float>& input,
                              std::vector<float>& output,
                              std::vector<uint8_t>& mask,
                              float p,
                              uint64_t seed,
                              uint64_t offset) {
  const float scale = 1.0f / p;
  constexpr size_t threads = 512 * 256 / VEC;
  const size_t rounded = (input.size() + threads * 4 - 1) / (threads * 4) * (threads * 4);
  for (size_t tid = 0; tid < threads; ++tid) {
    DropoutPhilox rng(seed, tid, offset);
    const size_t start = VEC == 1 ? tid : tid * VEC;
    const size_t limit = VEC == 1 ? rounded : input.size();
    const size_t stride = threads * (VEC == 1 ? 4 : VEC);
    for (size_t linear = start; linear < limit; linear += stride) {
      // The original VEC2 loop never toggles gridxvec_loop_state from zero:
      // it consumes a fresh float4 and uses only x/y on every iteration.
      const auto random = rng.uniform4();
      for (int lane = 0; lane < (VEC == 1 ? 4 : VEC); ++lane) {
        const size_t i = linear + (VEC == 1 ? threads * lane : lane);
        // Partial vectors retain the serial port's defined tail extension.
        if (i < input.size()) {
          const uint8_t keep = static_cast<uint8_t>(random[lane] < p);
          mask[i] = keep;
          output[i] = input[i] * static_cast<float>(keep) * scale;
        }
      }
    }
  }
}

template <int VEC>
static void run_path(const char* label, const std::vector<float>& input,
                     std::vector<float>& output, std::vector<uint8_t>& mask,
                     int repeat) {
  const uint64_t seed = 12345678;
  const uint64_t offset = 87654321;

  const auto start = std::chrono::steady_clock::now();
  for (int iter = 1; iter <= repeat; ++iter) {
    const float p = static_cast<float>(iter) / static_cast<float>(repeat);
    fused_dropout_cpu<VEC>(input, output, mask, p, seed, offset);
  }
  const auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Total kernel execution time (%s) %lf (s)\n", label, time * 1e-9);
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const int64_t nelem = std::atoll(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (nelem < 0 || repeat <= 0) return 1;

  std::vector<float> input(static_cast<size_t>(nelem), 0.1f);
  std::vector<float> output(static_cast<size_t>(nelem), 0.0f);
  std::vector<uint8_t> mask(static_cast<size_t>(nelem), 0);

  run_path<1>("VEC1", input, output, mask, repeat);
  run_path<2>("VEC2", input, output, mask, repeat);
  run_path<4>("VEC4", input, output, mask, repeat);

  return 0;
}

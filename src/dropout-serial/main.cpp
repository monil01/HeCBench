#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

template <int VEC>
static void fused_dropout_cpu(const std::vector<float>& input,
                              std::vector<float>& output,
                              std::vector<uint8_t>& mask,
                              float p,
                              uint64_t seed,
                              uint64_t offset) {
  const float scale = 1.0f / p;
  std::mt19937_64 rng(seed + offset + static_cast<uint64_t>(VEC));
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);

  for (size_t i = 0; i < input.size(); i += VEC) {
    for (int lane = 0; lane < VEC && i + lane < input.size(); ++lane) {
      const uint8_t keep = static_cast<uint8_t>(dist(rng) < p);
      mask[i + lane] = keep;
      output[i + lane] = input[i + lane] * static_cast<float>(keep) * scale;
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

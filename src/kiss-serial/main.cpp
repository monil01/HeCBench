#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif

#include "kiss.cuh"

template <class T, class Rng>
void uniform_distribution(std::vector<T>& out, std::uint32_t seed) {
  for (std::uint64_t i = 0; i < out.size(); ++i) {
    const std::uint32_t tid = static_cast<std::uint32_t>(i);
    const std::uint32_t local_seed =
        kiss::hashers::MurmurHash<std::uint32_t>::hash(seed + tid);
    Rng rng{local_seed};
    out[i] = rng.template next<T>();
  }
}

int main(int argc, char* argv[]) {
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = std::atoi(argv[1]);
  if (repeat <= 0) return 1;

  using data_t = std::uint64_t;
  using rng_t = kiss::Kiss<data_t>;

  static constexpr std::uint64_t n = 1UL << 20;
  static constexpr std::uint32_t seed = 42;

  std::vector<data_t> data(n, 0);

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    uniform_distribution<data_t, rng_t>(data, seed);
  }
  const auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of kernel: %f (us)\n",
              (time * 1e-3) / repeat);

  std::printf("\nThe first 10 random numbers:\n");
  for (std::uint64_t i = 0; i < 10; ++i) {
    std::printf("%lu\n", data[i]);
  }

  return 0;
}

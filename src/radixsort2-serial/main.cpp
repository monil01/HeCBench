#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

static bool has_flag(int argc, char **argv, const char *name) {
  const std::string prefix = std::string("-") + name;
  for (int i = 1; i < argc; ++i)
    if (argv[i] == prefix || std::string(argv[i]).find(prefix + "=") == 0)
      return true;
  return false;
}

static int flag_int(int argc, char **argv, const char *name, int fallback) {
  const std::string prefix = std::string("-") + name + "=";
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg.find(prefix) == 0) return std::atoi(arg.c_str() + prefix.size());
  }
  return fallback;
}

template <typename T>
static bool test_sort(int argc, char **argv, bool float_keys) {
  const int n = flag_int(argc, argv, "n", 1048576);
  const int keybits = flag_int(argc, argv, "keybits", 32);
  const int iterations = flag_int(argc, argv, "iterations", n >= 16777216 ? 10 : 100);
  const bool keys_only = has_flag(argc, argv, "keysonly");
  const bool quiet = has_flag(argc, argv, "quiet");

  if (n < 0) {
    std::printf("Error: elements must be > 0, elements=%d is invalid\n", n);
    return true;
  }
  if (keybits <= 0) {
    std::printf("Error: keybits must be > 0, keybits=%d is invalid\n", keybits);
    return true;
  }
  if (iterations <= 0) {
    std::printf("Error: iterations must be > 0, iterations=%d is invalid\n", iterations);
    return true;
  }
  if (!quiet)
    std::printf("\nSorting %d %d-bit %s keys %s\n\n", n, keybits,
                float_keys ? "float" : "unsigned int",
                keys_only ? "(only)" : "and values");

  std::vector<T> original(n), keys(n);
  std::vector<unsigned int> original_values, values;
  std::mt19937 rng(19937);
  if (float_keys) {
    std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
    for (int i = 0; i < n; ++i) original[i] = distribution(rng);
  } else {
    std::uniform_int_distribution<unsigned int> distribution(0, UINT_MAX);
    for (int i = 0; i < n; ++i) original[i] = distribution(rng);
  }
  if (!keys_only) {
    original_values.resize(n);
    for (int i = 0; i < n; ++i) original_values[i] = static_cast<unsigned int>(i);
  }

  double total_seconds = 0.0;
  for (int iteration = 0; iteration < iterations; ++iteration) {
    keys = original;
    if (!keys_only) values = original_values;
    const auto start = std::chrono::steady_clock::now();
    if (keys_only) {
      std::sort(keys.begin(), keys.end());
    } else {
      std::vector<std::pair<T, unsigned int>> pairs(n);
      for (int i = 0; i < n; ++i) pairs[i] = {keys[i], values[i]};
      std::sort(pairs.begin(), pairs.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });
      for (int i = 0; i < n; ++i) {
        keys[i] = pairs[i].first;
        values[i] = pairs[i].second;
      }
    }
    const auto end = std::chrono::steady_clock::now();
    total_seconds += std::chrono::duration<double>(end - start).count();
  }

  const double average = total_seconds / iterations;
  std::printf("Throughput = %.4f MElements/s, Time = %.5lf s\n",
              average > 0.0 ? 1.0e-6 * n / average : 0.0, average);
  return std::is_sorted(keys.begin(), keys.end());
}

int main(int argc, char **argv) {
  std::printf("%s Starting...\n\n", argv[0]);
  if (has_flag(argc, argv, "help")) {
    std::printf("Command line: radixSortThrust [-option]\n"
                "-n=<N> -keybits=bits -keysonly -float -iterations=<N> -quiet\n");
    return 0;
  }
  const bool float_keys = has_flag(argc, argv, "float");
  const bool passed = float_keys ? test_sort<float>(argc, argv, true)
                                 : test_sort<unsigned int>(argc, argv, false);
  std::printf(passed ? "PASS\n" : "FAIL\n");
  return passed ? 0 : 1;
}

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

template <typename T>
void sort_key_value(int n, int repeat, bool verify) {
  std::printf("Number of keys is %d and the size of each value in bytes is %zu\n",
              n, sizeof(T));

  std::vector<int> keys(n);
  std::vector<T> vals(n);
  std::iota(keys.begin(), keys.end(), 0);

  std::mt19937 rng(123);
  bool ok = true;
  double total_time = 0.0;

  for (int r = 0; r < repeat; ++r) {
    std::shuffle(keys.begin(), keys.end(), rng);
    for (int i = 0; i < n; ++i) vals[i] = static_cast<T>(keys[i] % 256);

    std::vector<std::pair<int, T>> items(n);
    for (int i = 0; i < n; ++i) items[i] = {keys[i], vals[i]};

    const auto start = std::chrono::steady_clock::now();
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    const auto end = std::chrono::steady_clock::now();

    for (int i = 0; i < n; ++i) {
      keys[i] = items[i].first;
      vals[i] = items[i].second;
    }

    total_time +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }

  if (!verify) {
    std::printf("Average sort time %f (us)\n", (total_time * 1e-3) / repeat);
  } else {
    for (int i = 0; i < n; ++i) {
      if (keys[i] != i || vals[i] != static_cast<T>(i % 256)) {
        ok = false;
        break;
      }
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
  }
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of keys> <repeat>\n", argv[0]);
    return 1;
  }

  const int size = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (size < 0 || repeat <= 0) return 1;

  std::printf("\nWarmup and verify\n");
  sort_key_value<unsigned char>(size, repeat, true);
  sort_key_value<short>(size, repeat, true);
  sort_key_value<int>(size, repeat, true);
  sort_key_value<long>(size, repeat, true);

  std::printf("\nPerformance evaluation\n");
  sort_key_value<unsigned char>(size, repeat, false);
  sort_key_value<short>(size, repeat, false);
  sort_key_value<int>(size, repeat, false);
  sort_key_value<long>(size, repeat, false);

  return 0;
}

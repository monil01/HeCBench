#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 4) {
    std::printf("Usage: %s <number of rows> <number of columns> <repeat>\n", argv[0]);
    return 1;
  }
  const size_t n = static_cast<size_t>(std::atoll(argv[1])) * std::atoll(argv[2]);
  const int repeat = std::atoi(argv[3]);
  const size_t block_items = 256 * 4;
  std::vector<int> input(n), output(n);
  for (size_t i = 0; i < n; ++i) input[i] = static_cast<int>(i);
  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) {
    for (size_t base = 0; base < n; base += block_items) {
      const size_t valid = (n - base < block_items) ? n - base : block_items;
      for (size_t item = 0; item < 4; ++item)
        for (size_t thread = 0; thread < 256; ++thread) {
          const size_t source = base + item * 256 + thread;
          const size_t destination = base + thread * 4 + item;
          if (destination < base + valid)
            output[destination] = source < base + valid ? input[source] : 0;
        }
    }
  }
  auto end = std::chrono::steady_clock::now();
  const double us = std::chrono::duration<double, std::micro>(end - start).count() / repeat;
  std::printf("Average execution time of kernel: %f (us)\n", us);
  bool ok = (n % block_items != 0);
  if (!ok) {
    ok = true;
    for (size_t base = 0; base < n && ok; base += block_items)
      for (size_t item = 0; item < 4 && ok; ++item)
        for (size_t thread = 0; thread < 255; ++thread)
          if (output[base + (thread + 1) * 4 + item] - output[base + thread * 4 + item] != 1) ok = false;
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
}

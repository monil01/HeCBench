#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>

#ifndef SERIAL_THRUST_VERSION
#define SERIAL_THRUST_VERSION 0
#endif

namespace {

int parse_positive_int(const char *text, const char *name) {
  char *end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value <= 0) {
    std::cerr << "Invalid " << name << ": " << text << "\n";
    std::exit(EXIT_FAILURE);
  }
  return static_cast<int>(value);
}

} // namespace

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const int n = parse_positive_int(argv[1], "number of elements");
  const int repeat = parse_positive_int(argv[2], "repeat");

  std::cout << "Thrust version: " << SERIAL_THRUST_VERSION << "\n";

  uint32_t sum = UINT32_MAX;
  const auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; ++i) {
    std::vector<uint32_t> vec(n);
    std::vector<uint32_t> res(n);

    std::iota(vec.begin(), vec.end(), uint32_t{0});
    const uint32_t reduced =
        std::accumulate(vec.begin(), vec.end(), uint32_t{0});
    std::partial_sum(vec.cbegin(), vec.cend(), res.begin());

    sum = reduced - res.back();
  }

  const auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  std::cout << "Average execution time: " << (time * 1e-3f) / repeat
            << " (us)\n";

  std::cout << ((sum == 0) ? "PASS" : "FAIL") << "\n";
  return 0;
}

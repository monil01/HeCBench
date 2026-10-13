// CLI/output/checksum derived from sa-cuda: Copyright (c) 2014 gangliao.
#include "suffix_array.h"
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>

static bool positive_int(const char* text, int& value) {
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(text, &end, 10);
  if (errno || end == text || *end || parsed < 1 || parsed > INT_MAX) return false;
  value = static_cast<int>(parsed);
  return true;
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::printf("Usage: %s <dataset> <dataset size> <repeat>\n", argv[0]);
    std::printf("size of dataset to evaluate (10 - 1000000)\n");
    return 1;
  }
  int n = 0, repeat = 0;
  if (!positive_int(argv[2], n) || n > 1000000 || !positive_int(argv[3], repeat)) {
    std::fprintf(stderr, "ERROR: size must be 1..1000000 and repeat must be a positive 32-bit integer\n");
    return 1;
  }
  try {
    const auto input = read_input(argv[1], n);
    std::vector<int> suffixes;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i) suffixes = construct_suffix_array(input);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    if (!valid_suffix_array(input, suffixes)) {
      std::fprintf(stderr, "ERROR: suffix array is not a complete lexicographically sorted permutation\n");
      return 1;
    }
    std::printf("Average suffix array construct time (input size = %d): %f (s)\n", n, seconds/repeat);
    std::printf("checksum = 0x%lx\n", static_cast<unsigned long>(source_checksum(suffixes)));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  return 0;
}

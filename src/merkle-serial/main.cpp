#include "rescue.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// An observable sink keeps every timed repetition alive under optimization.
static volatile uint64_t root_sink = 0;
static uint64_t benchmark(size_t n, bool dump) {
  std::vector<uint64_t> leaves(n * 4), nodes(n * 4, 0);
  std::mt19937 gen(19937);
  std::uniform_int_distribution<uint64_t> dis(1UL, MOD);
  for (uint64_t& x : leaves) x = dis(gen);
  auto start = std::chrono::steady_clock::now();
  merklize(leaves.data(), nodes.data(), n);
  auto stop = std::chrono::steady_clock::now();
  root_sink = nodes[4];
  if (dump) {
    for (size_t i = 0; i < leaves.size(); ++i)
      std::cout << "leaf " << i << ' ' << leaves[i] << '\n';
    for (size_t i = 4; i < nodes.size(); ++i)
      std::cout << "node " << i << ' ' << nodes[i] << '\n';
  }
#ifdef DEBUG
  // CUDA dumps uninitialized node zero. Use deterministic zero for that slot.
  for (size_t i = 0; i < nodes.size(); ++i)
    std::cout << i << ' ' << nodes[i] << '\n';
#endif
  return std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start).count();
}
int main(int argc, char** argv) {
  try {
#ifdef DEBUG
    size_t first = 256, last = 256, rounds = 1;
#else
    size_t first = size_t{1} << 20, last = size_t{1} << 24, rounds = 4;
#endif
    bool dump = false;
    // Source has no arguments. Explicit smoke mode is an added small test path.
    if (argc > 1) {
      if ((argc != 2 && argc != 3) || std::string(argv[1]) != "--smoke")
        throw std::runtime_error("usage: main [--smoke [--dump]]");
      if (argc == 3 && std::string(argv[2]) != "--dump")
        throw std::runtime_error("usage: main [--smoke [--dump]]");
      first = 64; last = 256; rounds = 1; dump = argc == 3;
    }
    std::cout << "\nMerklize ( approach 1 ) using Rescue Prime on F(2**64 - "
                 "2**32 + 1) elements\n\n";
    std::cout << std::setw(11) << "leaves" << "\t\t"
              << std::setw(15) << "total" << std::endl;
    for (size_t n = first; n <= last; n <<= 1) {
      if (dump) std::cout << "case " << n << '\n';
      double time = 0;
      for (size_t i = 0; i < rounds; ++i) time += benchmark(n, dump);
      std::cout << std::setw(11) << std::right << n << "\t\t"
                << std::setw(15) << time / rounds * 1e-6 << " ms" << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}

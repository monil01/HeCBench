#include "rescue.hpp"
#include <iostream>
#include <random>

int main() {
  const uint64_t edge[] = {0, 1, 2, 0xffffffffULL, 0x100000000ULL,
                          MOD - 2, MOD - 1, MOD, MOD + 1, UINT64_MAX};
  auto emit = [](uint64_t a, uint64_t b) {
    std::cout << "field " << a << ' ' << b << ' ' << add(a, b) << ' '
              << mul(a, b) << ' ' << sbox(a) << ' ' << inv_sbox(a) << '\n';
  };
  for (uint64_t a : edge) for (uint64_t b : edge) emit(a, b);
  std::mt19937_64 rng(12345);
  for (unsigned i = 0; i < 1000; ++i) { uint64_t a = rng(), b = rng(); emit(a, b); }
  for (size_t count = 0; count <= 33; ++count) {
    uint64_t input[33], output[4];
    for (size_t i = 0; i < count; ++i) input[i] = i * i + 1;
    hash_elements(input, count, output);
    std::cout << "hash " << count;
    for (uint64_t x : output) std::cout << ' ' << x;
    std::cout << '\n';
  }
}

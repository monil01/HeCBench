#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "bwt.hpp"

#define NOW std::chrono::high_resolution_clock::now()

static bool rotation_less(int a, int b, const char *sequence, int n) {
  for (int i = 0; i < n; ++i) {
    char ca = sequence[(a + i) % n];
    char cb = sequence[(b + i) % n];
    if (ca != cb) {
      return ca < cb;
    }
  }
  return false;
}

static std::string bwt_cpu(const std::string sequence) {
  const int n = (int)sequence.size();
  const char *sequence_cstr = sequence.c_str();
  std::vector<int> table((size_t)n);

  for (int i = 0; i < n; ++i) {
    table[(size_t)i] = i;
  }

  std::sort(table.begin(), table.end(),
            [sequence_cstr, n](int a, int b) {
              return rotation_less(a, b, sequence_cstr, n);
            });

  std::string transformed_sequence;
  transformed_sequence.resize((size_t)n);
  for (int i = 0; i < n; ++i) {
    transformed_sequence[(size_t)i] = sequence_cstr[(n + table[(size_t)i] - 1) % n];
  }
  return transformed_sequence;
}

int main(int argc, char const *argv[]) {
  const int N = (argc > 1) ? std::atoi(argv[1]) : 1000000;
  if (N <= 0) {
    std::cout << "sequence length must be positive" << std::endl;
    return 1;
  }

  std::cout << "running a sample sequence of length " << N << std::endl;

  std::string alphabet("ATCG");
  std::srand(123);
  char *sequence = (char *)std::malloc((size_t)(N + 1) * sizeof(char));
  if (sequence == NULL) {
    std::cout << "allocation failed" << std::endl;
    return 1;
  }

  for (int i = 0; i < N; ++i) {
    sequence[i] = alphabet[(size_t)(std::rand() % (int)alphabet.size())];
  }
  sequence[N] = ETX;

  auto start = NOW;
  std::string cpu_seq = bwt_cpu(sequence);
  auto cpu_time = std::chrono::duration_cast<std::chrono::milliseconds>(NOW - start);

  start = NOW;
  std::string serial_seq = bwt(sequence);
  auto serial_time = std::chrono::duration_cast<std::chrono::milliseconds>(NOW - start);

  std::cout << "Host time: " << cpu_time.count() << " ms" << std::endl;
  std::cout << "Device time: " << serial_time.count() << " ms" << std::endl;

  bool ok = (cpu_seq.compare(serial_seq) == 0);
  std::cout << (ok ? "PASS\n" : "FAIL\n");

  std::free(sequence);
  return ok ? 0 : 1;
}

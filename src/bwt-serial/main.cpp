#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <list>
#include <new>
#include <stdexcept>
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

  std::list<int> sorted_table(table.begin(), table.end());
  sorted_table.sort(
            [sequence_cstr, n](int a, int b) {
              return rotation_less(a, b, sequence_cstr, n);
            });

  std::string transformed_sequence;
  for (int index : sorted_table) {
    transformed_sequence += sequence_cstr[(n + index - 1) % n];
  }
  return transformed_sequence;
}

int main(int argc, char const *argv[]) {
  long parsed = 1000000;
  if (argc > 2) {
    std::cerr << "usage: " << argv[0] << " [sequence length]" << std::endl;
    return 1;
  }
  if (argc == 2) {
    char *end = NULL;
    errno = 0;
    parsed = std::strtol(argv[1], &end, 10);
    if (errno || end == argv[1] || *end != '\0') {
      std::cerr << "invalid sequence length" << std::endl;
      return 1;
    }
  }
  // Keep every source int index, n + rotation - 1, and padded table defined.
  if (parsed <= 0 || parsed > (1L << 30)) {
    std::cerr << "sequence length must be in [1, 1073741824]" << std::endl;
    return 1;
  }
  const int N = static_cast<int>(parsed);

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

  try {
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
  } catch (const std::exception &error) {
    std::free(sequence);
    std::cerr << "BWT failed: " << error.what() << std::endl;
    return 1;
  }
}

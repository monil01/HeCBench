#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bwt.hpp"

static bool compare_rotations(int a, int b, const char *genome, int n) {
  if (a < 0) return false;
  if (b < 0) return true;
  for (int i = 0; i < n; ++i) {
    char ca = genome[(a + i) % n];
    char cb = genome[(b + i) % n];
    if (ca != cb) {
      return ca < cb;
    }
  }
  return false;
}

static void generate_table(int *table, int table_size, int n) {
  for (int i = 0; i < table_size; ++i) {
    table[i] = (i < n) ? i : -1;
  }
}

static void bitonic_sort_step(int *table, int table_size,
                              int j, int k,
                              const char *genome, int n) {
  for (int i = 0; i < table_size; ++i) {
    int ixj = i ^ j;
    if (i < ixj) {
      bool forward = (i & k) == 0;
      int t1 = table[i];
      int t2 = table[ixj];
      if (compare_rotations(forward ? t2 : t1,
                            forward ? t1 : t2,
                            genome, n)) {
        table[i] = t2;
        table[ixj] = t1;
      }
    }
  }
}

static void reconstruct_sequence(const int *table,
                                 const char *sequence,
                                 char *transformed_sequence,
                                 int n) {
  for (int i = 0; i < n; ++i) {
    transformed_sequence[i] = sequence[(n + table[i] - 1) % n];
  }
}

std::pair<std::string, int *> bwt_with_suffix_array(const std::string sequence) {
  if (sequence.empty()) return std::make_pair(std::string(), (int *)NULL);
  if (sequence.size() > (size_t(1) << 30)) {
    throw std::length_error("sequence exceeds source int index range");
  }
  const int n = (int)sequence.size();
  int table_size = n;
  table_size--;
  table_size |= table_size >> 1;
  table_size |= table_size >> 2;
  table_size |= table_size >> 4;
  table_size |= table_size >> 8;
  table_size |= table_size >> 16;
  table_size++;

  int *table = (int *)std::malloc((size_t)table_size * sizeof(int));
  char *transformed_sequence = (char *)std::malloc((size_t)n * sizeof(char));
  if (table == NULL || transformed_sequence == NULL) {
    std::free(table);
    std::free(transformed_sequence);
    throw std::bad_alloc();
  }

  const char *sequence_cstr = sequence.c_str();
  generate_table(table, table_size, n);

  for (int k = 2; k <= table_size;) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      bitonic_sort_step(table, table_size, j, k, sequence_cstr, n);
    }
    if (k == table_size) break; // Avoid signed overflow after the last stage.
    k <<= 1;
  }
  reconstruct_sequence(table, sequence_cstr, transformed_sequence, n);

  std::string transformed;
  try {
    transformed.assign(transformed_sequence, n);
  } catch (...) {
    std::free(transformed_sequence);
    std::free(table);
    throw;
  }
  std::free(transformed_sequence);
  return std::make_pair(transformed, table);
}

std::string bwt(const std::string sequence) {
  std::pair<std::string, int *> data = bwt_with_suffix_array(sequence);
  std::free(data.second);
  return data.first;
}

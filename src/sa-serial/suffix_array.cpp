// Serial suffix algorithm; source CLI/checksum: Copyright (c) 2014 gangliao.
#include "suffix_array.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>

std::vector<unsigned char> read_input(const char* filename, int size) {
  std::ifstream file(filename, std::ios::binary);
  if (!file) throw std::runtime_error(std::string("Failed to open file ") + filename);
  std::vector<unsigned char> input(size);
  if (!file.read(reinterpret_cast<char*>(input.data()), size))
    throw std::runtime_error("dataset is shorter than the requested size");
  // CUDA uses (int)char and zero padding for DC3. Defined common domain:
  // nonzero positive ASCII bytes, with zero reserved for the end sentinel.
  for (unsigned char byte : input)
    if (!byte || byte > 127)
      throw std::runtime_error("source suffix input requires nonzero ASCII bytes (1..127)");
  return input;
}

static void counting_pass(const std::vector<int>& source, std::vector<int>& destination,
                          const std::vector<int>& ranks, int shift, int classes,
                          std::vector<int>& counts) {
  const int n = static_cast<int>(ranks.size());
  std::fill(counts.begin(), counts.begin()+classes+1, 0);
  for (int suffix : source) {
    const int key = suffix + shift < n ? ranks[suffix+shift] : 0;
    ++counts[key];
  }
  int total = 0;
  for (int key = 0; key <= classes; ++key) {
    const int occurrences = counts[key];
    counts[key] = total;
    total += occurrences;
  }
  for (int suffix : source) {
    const int key = suffix + shift < n ? ranks[suffix+shift] : 0;
    destination[counts[key]++] = suffix;
  }
}

std::vector<int> construct_suffix_array(const std::vector<unsigned char>& input) {
  const int n = static_cast<int>(input.size());
  if (n == 0) return {};
  for (unsigned char byte : input)
    if (!byte || byte > 127)
      throw std::runtime_error("source suffix input requires nonzero ASCII bytes (1..127)");
  std::vector<int> suffixes(n), temporary(n), ranks(n), next_ranks(n);
  std::vector<int> counts(std::max(n+1, 128));
  int classes = 0;
  for (int i = 0; i < n; ++i) {
    suffixes[i] = i;
    ranks[i] = input[i];
    classes = std::max(classes, ranks[i]);
  }
  // Ranks initially describe one character. Stable radix sorting on the
  // second then first rank makes ranks describe prefixes twice as long.
  // Zero ranks are strictly below all real ranks for out-of-input tails.
  for (int width = 1; ; width *= 2) {
    counting_pass(suffixes, temporary, ranks, width, classes, counts);
    counting_pass(temporary, suffixes, ranks, 0, classes, counts);
    int new_classes = 1;
    next_ranks[suffixes[0]] = new_classes;
    for (int i = 1; i < n; ++i) {
      const int previous = suffixes[i-1], current = suffixes[i];
      const int previous_tail = previous+width < n ? ranks[previous+width] : 0;
      const int current_tail = current+width < n ? ranks[current+width] : 0;
      if (ranks[previous] != ranks[current] || previous_tail != current_tail)
        ++new_classes;
      next_ranks[current] = new_classes;
    }
    ranks.swap(next_ranks);
    classes = new_classes;
    if (classes == n) break;
  }
  return suffixes;
}

bool valid_suffix_array(const std::vector<unsigned char>& input,
                        const std::vector<int>& suffixes) {
  const int n = static_cast<int>(input.size());
  if (suffixes.size() != input.size()) return false;
  std::vector<int> inverse(n, -1);
  for (int rank = 0; rank < n; ++rank) {
    const int suffix = suffixes[rank];
    if (suffix < 0 || suffix >= n || inverse[suffix] != -1) return false;
    inverse[suffix] = rank;
  }
  // A sorted permutation must also be sorted by (first byte, tail rank).
  // This is sufficient: repeatedly substituting the shorter suffix order
  // ends at the empty suffix, whose rank is -1.
  for (int rank = 1; rank < n; ++rank) {
    const int left = suffixes[rank-1], right = suffixes[rank];
    if (input[left] > input[right]) return false;
    if (input[left] == input[right]) {
      const int left_tail = left+1 < n ? inverse[left+1] : -1;
      const int right_tail = right+1 < n ? inverse[right+1] : -1;
      if (left_tail >= right_tail) return false;
    }
  }
  return true;
}

long source_checksum(const std::vector<int>& suffixes) {
  static_assert(sizeof(long) == 8, "source checksum uses LP64 long");
  long sum = 0;
  const int n = static_cast<int>(suffixes.size());
  for (int i = 0; i < n/2; ++i) {
    const int a = suffixes[2*i], b = suffixes[2*i+1];
    const int difference = std::abs(a-b);
    if (!difference) throw std::runtime_error("duplicate suffix in checksum");
    sum += (a+b)/difference;
  }
  if (n%2) sum -= suffixes[n-1];
  return sum;
}

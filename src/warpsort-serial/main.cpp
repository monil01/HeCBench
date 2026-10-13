#include "warpsort.h"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>

static std::vector<float> special_floats() {
  const float inf = std::numeric_limits<float>::infinity();
  const float denorm = std::numeric_limits<float>::denorm_min();
  return {inf, inf, -inf, -inf, 0.0f, 0.0f, -0.0f, -0.0f,
          denorm * 4, denorm, denorm, -denorm, -denorm, -denorm * 4};
}

static bool test(std::vector<float> values, int repeat, bool indexed,
                 std::mt19937& random) {
  std::vector<float> expected = values;
  // Independent oracle: std::sort is not used by serial_sort.
  std::sort(expected.begin(), expected.end(), std::greater<float>());
  double nanoseconds = 0;
  for (int iteration = 0; iteration < repeat; ++iteration) {
    std::shuffle(values.begin(), values.end(), random);
    const auto out = serial_sort(values, indexed, nanoseconds);
    if (out.size() != expected.size()) return false;
    std::vector<bool> seen(values.size(), false);
    for (size_t j = 0; j < out.size(); ++j) {
      if (out[j].key != expected[j]) return false;
      if (indexed) {
        const int index = out[j].index;
        if (index < 0 || index >= static_cast<int>(values.size()) ||
            seen[index] || out[j].key != values[index]) return false;
        seen[index] = true;
      }
    }
  }
  std::printf("Size = %3d | average kernel execution time: %f (us)\n",
              static_cast<int>(values.size()), nanoseconds / (1000.0 * repeat));
  return true;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(argv[1], &end, 10);
  if (errno || end == argv[1] || *end || parsed <= 0 || parsed > INT_MAX) {
    std::fprintf(stderr, "repeat must be a positive integer no greater than INT_MAX\n");
    return 1;
  }
  const int repeat = static_cast<int>(parsed);
  std::mt19937 random(123);
  bool all_ok = true;
  bool ok = test(special_floats(), repeat, false, random);
  std::printf("test_sort: %s\n\n", ok ? "PASS" : "FAIL");
  all_ok = all_ok && ok;
  for (int group = 0; group < 2; ++group) {
    ok = true;
    for (int size = 16; size <= 128; size *= 2) {
      std::vector<float> values(size);
      for (int i = 0; i < size; ++i) values[i] = static_cast<float>(i + (group == 0));
      if (!test(values, repeat, group == 1, random)) { ok = false; break; }
    }
    std::printf("%s: %s\n\n", group == 0 ? "test_sortInRegisters" :
                "test_sortIndicesInRegisters", ok ? "PASS" : "FAIL");
    all_ok = all_ok && ok;
  }
  return all_ok ? 0 : 1;
}

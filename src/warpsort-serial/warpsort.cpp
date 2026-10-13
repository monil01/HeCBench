#include "warpsort.h"
#include <chrono>
#include <climits>
#include <limits>
#include <stdexcept>

static bool greater(const Entry& a, const Entry& b, bool indexed) {
  return a.key > b.key || (indexed && a.key == b.key && a.index > b.index);
}

std::vector<Entry> serial_sort(const std::vector<float>& input, bool indexed,
                               double& nanoseconds) {
  if (input.empty() || input.size() > 128)
    throw std::invalid_argument("warpsort supports 1 through 128 keys");
  const int count = static_cast<int>(input.size());
  const int padded = ((count + 31) / 32) * 32;
  std::vector<Entry> values(padded), scratch(padded);
  const auto start = std::chrono::steady_clock::now();
  // CUDA loads consecutive 32-key register lists with -infinity padding.
  for (int i = 0; i < padded; ++i)
    values[i] = i < count ? Entry{input[i], i}
                         : Entry{-std::numeric_limits<float>::infinity(), INT_MIN};
  for (int base = 0; base < padded; base += 32) {
    // The warp's XOR compare/exchange network, executed on host arrays.
    for (int width = 2; width <= 32; width *= 2) {
      for (int stride = width / 2; stride > 0; stride /= 2) {
        for (int lane = 0; lane < 32; ++lane) {
          const int peer = lane ^ stride;
          if (peer <= lane) continue;
          const bool descending = (lane & width) == 0;
          Entry& a = values[base + lane];
          Entry& b = values[base + peer];
          if (descending ? greater(b, a, indexed) : greater(a, b, indexed)) {
            const Entry temp = a;
            a = b;
            b = temp;
          }
        }
      }
    }
  }
  // Merge sorted register lists with ordinary sequential comparisons.
  for (int width = 32; width < padded; width *= 2) {
    for (int base = 0; base < padded; base += 2 * width) {
      const int middle = base + width < padded ? base + width : padded;
      const int end = base + 2 * width < padded ? base + 2 * width : padded;
      int left = base, right = middle;
      for (int dst = base; dst < end; ++dst) {
        if (left < middle && (right == end ||
            !greater(values[right], values[left], indexed)))
          scratch[dst] = values[left++];
        else
          scratch[dst] = values[right++];
      }
    }
    values.swap(scratch);
  }
  const auto end = std::chrono::steady_clock::now();
  nanoseconds += std::chrono::duration<double, std::nano>(end - start).count();
  values.resize(count);
  return values;
}

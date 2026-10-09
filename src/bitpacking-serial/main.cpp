#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

static void pack(const std::vector<int32_t>& input, int bits, int32_t minimum,
                 std::vector<uint8_t>& output) {
  const size_t bytes = (input.size() * static_cast<size_t>(bits) + 7) / 8;
  output.assign(bytes, 0);
  const uint32_t mask = (1u << bits) - 1u;
  for (size_t i = 0; i < input.size(); ++i) {
    uint32_t value = static_cast<uint32_t>(input[i] - minimum) & mask;
    const size_t bit = i * static_cast<size_t>(bits);
    for (int b = 0; b < bits; ++b) {
      if (value & (1u << b)) output[(bit + static_cast<size_t>(b)) / 8] |=
          static_cast<uint8_t>(1u << ((bit + static_cast<size_t>(b)) % 8));
    }
  }
}

static int32_t unpack(const std::vector<uint8_t>& data, int bits,
                      int32_t minimum, size_t index) {
  uint32_t value = 0;
  const size_t bit = index * static_cast<size_t>(bits);
  for (int b = 0; b < bits; ++b)
    value |= static_cast<uint32_t>((data[(bit + b) / 8] >> ((bit + b) % 8)) & 1u) << b;
  return minimum + static_cast<int32_t>(value);
}

int main() {
  const int offset = 87231;
  const int requested_bits = 13;
  const std::vector<size_t> sizes{2, 123, 3411, 83621, 872163, 100000001};
  std::vector<int32_t> source(sizes.back());
  std::srand(0);
  for (int32_t& value : source)
    value = std::abs(static_cast<int32_t>(std::rand())) % std::numeric_limits<int32_t>::max();

  std::vector<int32_t> input(sizes.back());
  std::vector<uint8_t> packed;
  for (size_t n : sizes) {
    for (size_t i = 0; i < n; ++i)
      input[i] = (source[i] & ((1u << requested_bits) - 1u)) + offset;
    int32_t minimum = input[0], maximum = input[0];
    for (size_t i = 1; i < n; ++i) {
      if (input[i] < minimum) minimum = input[i];
      if (input[i] > maximum) maximum = input[i];
    }
    const uint32_t range = static_cast<uint32_t>(maximum - minimum);
    int bits = range == 0 ? 0 : 32 - __builtin_clz(range);
    if (bits == 0) bits = 1; // the reference intentionally does not unpack 0 bits

    std::printf("Size = %10zu\n", n);
    auto start = std::chrono::steady_clock::now();
    pack(std::vector<int32_t>(input.begin(), input.begin() + n), bits, minimum, packed);
    auto end = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(end - start).count();
    std::printf("Device offload time = %f (s)\n", seconds);

    assert(bits <= requested_bits);
    const size_t samples = static_cast<size_t>(std::sqrt(static_cast<double>(n))) + 1;
    bool ok = true;
    for (size_t i = 0; i < samples; ++i) {
      const size_t index = static_cast<uint32_t>(source[i]) % n;
      if (unpack(packed, bits, minimum, index) != input[index]) { ok = false; break; }
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
  }
}

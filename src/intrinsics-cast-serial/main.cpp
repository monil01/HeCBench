#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

template <typename To, typename From>
static To bit_cast_copy(const From value)
{
  To out;
  std::memcpy(&out, &value, sizeof(out));
  return out;
}

// CUDA's integer-to-floating intrinsics specify the rounding direction.
// Encode the rounded integer significand directly, without a wider FP type
// or a dependence on the host floating-point rounding mode.
template <typename To, typename From>
static To integer_to_fp(const From x, const int mode)
{
  static_assert(std::is_integral<From>::value, "integer source required");
  static_assert(std::is_same<To, float>::value || std::is_same<To, double>::value,
                "IEEE binary32 or binary64 destination required");
  static_assert(std::numeric_limits<To>::is_iec559, "IEEE representation required");
  using Unsigned = typename std::make_unsigned<From>::type;
  using Bits = typename std::conditional<sizeof(To) == 4, uint32_t, uint64_t>::type;
  const bool negative = std::is_signed<From>::value && x < 0;
  const Unsigned magnitude = negative ? Unsigned(0) - static_cast<Unsigned>(x) :
                                       static_cast<Unsigned>(x);
  const uint64_t value = magnitude;
  if (!value) return To(0);
  const int fraction_bits = sizeof(To) == 4 ? 23 : 52;
  const int exponent_bias = sizeof(To) == 4 ? 127 : 1023;
  int exponent = 0;
  for (uint64_t t = value; t >>= 1;) ++exponent;
  uint64_t significand;
  if (exponent <= fraction_bits) {
    significand = value << (fraction_bits - exponent);
  } else {
    const int shift = exponent - fraction_bits;
    significand = value >> shift;
    const uint64_t remainder = value & ((uint64_t(1) << shift) - 1);
    const uint64_t halfway = uint64_t(1) << (shift - 1);
    const bool increment = mode == 1 ? (remainder > halfway ||
                            (remainder == halfway && (significand & 1))) :
                           mode == 0 ? (negative && remainder != 0) :
                           mode == 2 ? (!negative && remainder != 0) : false;
    significand += increment;
    if (significand == (uint64_t(1) << (fraction_bits + 1))) {
      significand >>= 1;
      ++exponent;
    }
  }
  const Bits encoded = static_cast<Bits>(
      (uint64_t(negative) << (sizeof(To) * 8 - 1)) |
      (uint64_t(exponent + exponent_bias) << fraction_bits) |
      (significand - (uint64_t(1) << fraction_bits)));
  return bit_cast_copy<To>(encoded);
}

template <typename Float>
static Float round_nearest_even(const Float x)
{
  using Bits = typename std::conditional<sizeof(Float) == 4, uint32_t, uint64_t>::type;
  const int fraction_bits = sizeof(Float) == 4 ? 23 : 52;
  const int bias = sizeof(Float) == 4 ? 127 : 1023;
  const Bits sign_mask = Bits(1) << (sizeof(Float) * 8 - 1);
  const Bits bits = bit_cast_copy<Bits>(x), sign = bits & sign_mask;
  Bits magnitude = bits & ~sign_mask;
  const int exponent = int(magnitude >> fraction_bits) - bias;
  if (exponent >= fraction_bits) return x; // Already integral (or nonfinite).
  if (exponent < 0) {
    magnitude = magnitude > bit_cast_copy<Bits>(Float(0.5)) ?
                bit_cast_copy<Bits>(Float(1)) : Bits(0);
  } else {
    const int shift = fraction_bits - exponent;
    const Bits mask = (Bits(1) << shift) - 1, remainder = magnitude & mask;
    const Bits halfway = Bits(1) << (shift - 1);
    magnitude &= ~mask;
    if (remainder > halfway || (remainder == halfway && ((magnitude >> shift) & 1)))
      magnitude += Bits(1) << shift;
  }
  return bit_cast_copy<Float>(sign | magnitude);
}

static int32_t double_hiint(const double x)
{
  const uint64_t bits = bit_cast_copy<uint64_t>(x);
  return static_cast<int32_t>(bits >> 32);
}

static int32_t double_loint(const double x)
{
  const uint64_t bits = bit_cast_copy<uint64_t>(x);
  return static_cast<int32_t>(bits & 0xffffffffu);
}

static double hiloint2double(const int32_t hi, const int32_t lo)
{
  const uint64_t bits = (static_cast<uint64_t>(static_cast<uint32_t>(hi)) << 32) |
                        static_cast<uint32_t>(lo);
  return bit_cast_copy<double>(bits);
}

static long long cast1(const double x)
{
  int32_t r1 = 0;
  uint32_t r2 = 0;
  int64_t r3 = 0;
  uint64_t r4 = 0;
  const float xf = static_cast<float>(x);

  r1 ^= double_hiint(x);
  r1 ^= double_loint(x);
  r1 ^= static_cast<int32_t>(std::floor(x));
  r1 ^= static_cast<int32_t>(round_nearest_even(x));
  r1 ^= static_cast<int32_t>(std::ceil(x));
  r1 ^= static_cast<int32_t>(std::trunc(x));
  r1 ^= static_cast<int32_t>(std::floor(xf));
  r1 ^= static_cast<int32_t>(round_nearest_even(xf));
  r1 ^= static_cast<int32_t>(std::ceil(xf));
  r1 ^= static_cast<int32_t>(std::trunc(xf));
  r1 ^= bit_cast_copy<int32_t>(xf);

  r2 ^= static_cast<uint32_t>(std::floor(x));
  r2 ^= static_cast<uint32_t>(round_nearest_even(x));
  r2 ^= static_cast<uint32_t>(std::ceil(x));
  r2 ^= static_cast<uint32_t>(std::trunc(x));
  r2 ^= static_cast<uint32_t>(std::floor(xf));
  r2 ^= static_cast<uint32_t>(round_nearest_even(xf));
  r2 ^= static_cast<uint32_t>(std::ceil(xf));
  r2 ^= static_cast<uint32_t>(std::trunc(xf));
  r2 ^= bit_cast_copy<uint32_t>(xf);

  r3 ^= static_cast<int64_t>(std::floor(x));
  r3 ^= static_cast<int64_t>(round_nearest_even(x));
  r3 ^= static_cast<int64_t>(std::ceil(x));
  r3 ^= static_cast<int64_t>(std::trunc(x));
  r3 ^= static_cast<int64_t>(std::floor(xf));
  r3 ^= static_cast<int64_t>(round_nearest_even(xf));
  r3 ^= static_cast<int64_t>(std::ceil(xf));
  r3 ^= static_cast<int64_t>(std::trunc(xf));
  r3 ^= bit_cast_copy<int64_t>(x);

  r4 ^= static_cast<uint64_t>(std::floor(x));
  r4 ^= static_cast<uint64_t>(round_nearest_even(x));
  r4 ^= static_cast<uint64_t>(std::ceil(x));
  r4 ^= static_cast<uint64_t>(std::trunc(x));
  r4 ^= static_cast<uint64_t>(std::floor(xf));
  r4 ^= static_cast<uint64_t>(round_nearest_even(xf));
  r4 ^= static_cast<uint64_t>(std::ceil(xf));
  r4 ^= static_cast<uint64_t>(std::trunc(xf));

  const uint32_t first = static_cast<uint32_t>(r1) + r2;
  const uint64_t result = uint64_t(first) + (static_cast<uint64_t>(r3) + r4);
  return bit_cast_copy<long long>(result);
}

static long long cast2(const long long x)
{
  float r1 = 0.0f;
  double r2 = 0.0;
  const int32_t xi = static_cast<int32_t>(x);
  const uint32_t xu = static_cast<uint32_t>(x);
  const uint64_t xull = static_cast<uint64_t>(x);

  r1 += static_cast<float>(hiloint2double(static_cast<int32_t>(x >> 32), xi));
  r1 += integer_to_fp<float>(xi, 0);
  r1 += integer_to_fp<float>(xi, 1);
  r1 += integer_to_fp<float>(xi, 2);
  r1 += integer_to_fp<float>(xi, 3);
  r1 += integer_to_fp<float>(xu, 0);
  r1 += integer_to_fp<float>(xu, 1);
  r1 += integer_to_fp<float>(xu, 2);
  r1 += integer_to_fp<float>(xu, 3);
  r1 += bit_cast_copy<float>(xi);
  r1 += bit_cast_copy<float>(xu);
  r1 += integer_to_fp<float>(x, 0);
  r1 += integer_to_fp<float>(x, 1);
  r1 += integer_to_fp<float>(x, 2);
  r1 += integer_to_fp<float>(x, 3);
  r1 += integer_to_fp<float>(xull, 0);
  r1 += integer_to_fp<float>(xull, 1);
  r1 += integer_to_fp<float>(xull, 2);
  r1 += integer_to_fp<float>(xull, 3);

  r2 += integer_to_fp<double>(xi, 1);
  r2 += integer_to_fp<double>(xu, 1);
  r2 += integer_to_fp<double>(x, 0);
  r2 += integer_to_fp<double>(x, 1);
  r2 += integer_to_fp<double>(x, 2);
  r2 += integer_to_fp<double>(x, 3);
  r2 += integer_to_fp<double>(xull, 0);
  r2 += integer_to_fp<double>(xull, 1);
  r2 += integer_to_fp<double>(xull, 2);
  r2 += integer_to_fp<double>(xull, 3);
  r2 += bit_cast_copy<double>(x);

  return bit_cast_copy<long long>(static_cast<double>(r1) + r2);
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const int n = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (n < 0 || repeat <= 0) {
    std::printf("Invalid arguments\n");
    return 1;
  }

  std::vector<double> input1(static_cast<size_t>(n));
  std::vector<long long> output1(static_cast<size_t>(n));
  std::vector<long long> input2(static_cast<size_t>(n));
  std::vector<long long> output2(static_cast<size_t>(n));

  for (int i = 1; i <= n; i++) {
    input1[static_cast<size_t>(i - 1)] = 22.44 / i;
    input2[static_cast<size_t>(i - 1)] = 0x403670A3D70A3D71LL;
  }

  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    for (int i = 0; i < n; i++) {
      output1[static_cast<size_t>(i)] = cast1(input1[static_cast<size_t>(i)]);
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of the cast intrinsics kernel (from FP): %f (us)\n",
              (time * 1e-3f) / repeat);

  long long checksum1 = 0;
  for (int i = 0; i < n; i++) {
    checksum1 ^= output1[static_cast<size_t>(i)];
  }
  std::printf("Checksum = %llx\n", checksum1);

  start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    for (int i = 0; i < n; i++) {
      output2[static_cast<size_t>(i)] = cast2(input2[static_cast<size_t>(i)]);
    }
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of the cast intrinsics kernel (to FP): %f (us)\n",
              (time * 1e-3f) / repeat);

  long long checksum2 = 0;
  for (int i = 0; i < n; i++) {
    checksum2 ^= output2[static_cast<size_t>(i)];
  }
  std::printf("Checksum = %llx\n", checksum2);

  return 0;
}

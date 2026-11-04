#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <limits>
#include <type_traits>

static uint64_t rounded_shift(uint64_t value, unsigned shift)
{
  if (shift >= 64) return 0;
  const uint64_t whole = value >> shift;
  const uint64_t remainder = value & ((uint64_t(1) << shift) - 1);
  const uint64_t halfway = uint64_t(1) << (shift - 1);
  return whole + (remainder > halfway || (remainder == halfway && (whole & 1)));
}

// Direct binary64-to-16-bit RNE, matching CUDA's double constructors.
template<unsigned ExponentBits, unsigned FractionBits>
static uint16_t encode16(double value)
{
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint16_t sign = uint16_t((bits >> 48) & 0x8000);
  const unsigned exponent = unsigned((bits >> 52) & 0x7ff);
  const uint64_t fraction = bits & 0xfffffffffffffULL;
  const unsigned all_exponents = (1u << ExponentBits) - 1;
  const int bias = (1 << (ExponentBits - 1)) - 1;
  if (exponent == 0x7ff)
    return sign | uint16_t(all_exponents << FractionBits) |
           (fraction ? uint16_t(1u << (FractionBits - 1)) : 0);
  if (!exponent) return sign;
  int power = int(exponent) - 1023;
  const uint64_t significand = (uint64_t(1) << 52) | fraction;
  if (power < 1 - bias) {
    const unsigned shift = unsigned(52 + 1 - bias - int(FractionBits) - power);
    return sign | uint16_t(rounded_shift(significand, shift));
  }
  uint64_t rounded = rounded_shift(significand, 52 - FractionBits);
  if (rounded == (uint64_t(1) << (FractionBits + 1))) {
    rounded >>= 1;
    ++power;
  }
  if (power > bias) return sign | uint16_t(all_exponents << FractionBits);
  return sign | uint16_t((power + bias) << FractionBits) |
         uint16_t(rounded & ((1u << FractionBits) - 1));
}

template<unsigned ExponentBits, unsigned FractionBits>
static float decode16(uint16_t bits)
{
  const unsigned exponent = (bits >> FractionBits) & ((1u << ExponentBits) - 1);
  const unsigned fraction = bits & ((1u << FractionBits) - 1);
  const int bias = (1 << (ExponentBits - 1)) - 1;
  float value;
  if (exponent == ((1u << ExponentBits) - 1))
    value = fraction ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
  else if (!exponent)
    value = std::ldexp(float(fraction), 1 - bias - int(FractionBits));
  else
    value = std::ldexp(float((1u << FractionBits) | fraction), int(exponent) - bias - int(FractionBits));
  return (bits & 0x8000) ? -value : value;
}

class Float16Like {
public:
  Float16Like() : bits_(0) {}
  Float16Like(double value) : bits_(encode16<5,10>(value)) {}
  operator float() const { return decode16<5,10>(bits_); }
  operator double() const { return static_cast<float>(*this); }

private:
  uint16_t bits_;
};

class BFloat16Like {
public:
  BFloat16Like() : bits_(0) {}
  BFloat16Like(double value) : bits_(encode16<8,7>(value)) {}
  operator float() const { return decode16<8,7>(bits_); }
  operator double() const { return static_cast<float>(*this); }

private:
  uint16_t bits_;
};

static_assert(sizeof(Float16Like) == 2 && sizeof(BFloat16Like) == 2,
              "CUDA FP16 and BF16 use 16-bit storage");

template <typename T>
static double to_double(T value)
{
  return static_cast<double>(value);
}

template <typename T>
static void dot(const size_t num_elements, const int iterations)
{
  const T fill_value = static_cast<T>(std::sqrt(65504.0 / num_elements));
  std::vector<T> src_a(num_elements, fill_value);
  std::vector<T> src_b(num_elements, fill_value);

  double sum = 0.0;
  for (size_t i = 0; i < num_elements; ++i) {
    sum += static_cast<float>(src_a[i]) * static_cast<float>(src_b[i]);
  }

  T dst{};
  using Acc = typename std::conditional<std::is_same<T,double>::value,double,float>::type;
  auto start = std::chrono::steady_clock::now();
  for (int iter = 0; iter < iterations; iter++) {
    Acc acc = 0;
    Acc correction = 0;
    for (size_t i = 0; i < num_elements; ++i) {
      const Acc product = static_cast<Acc>(src_a[i]) * static_cast<Acc>(src_b[i]);
      if constexpr (std::is_same<Acc,float>::value) {
        const Acc adjusted = product - correction;
        const Acc updated = acc + adjusted;
        correction = (updated - acc) - adjusted;
        acc = updated;
      } else {
        acc += product;
      }
    }
    dst = static_cast<T>(acc);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  std::printf("Average cublasDotEx execution time %f (ms)\n",
              (time * 1e-6f) / iterations);
  std::printf("Host: %lf  Device: %lf\n", sum, to_double(dst));
  // The reference must have the same quantized output type as cublasDotEx.
  const double expected = to_double(static_cast<T>(static_cast<Acc>(sum)));
  const double actual = to_double(dst);
  const bool ok = (std::isfinite(expected) && std::isfinite(actual) &&
                   std::fabs(actual - expected) < 1e-1) ||
                  (std::isinf(expected) && actual == expected);
  std::printf("%s\n\n", ok ? "PASS" : "FAIL");
}

int main(int argc, char** argv)
{
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  const long long parsed_elements = std::atoll(argv[1]);
  const int iterations = std::atoi(argv[2]);
  if (parsed_elements < 1 || iterations < 1) {
    return 1;
  }
  const size_t num_elements = static_cast<size_t>(parsed_elements);

  std::printf("\nFP64 Dot\n");
  dot<double>(num_elements, iterations);
  std::printf("\nFP32 Dot\n");
  dot<float>(num_elements, iterations);
  std::printf("\nFP16 Dot\n");
  dot<Float16Like>(num_elements, iterations);
  std::printf("\nBF16 Dot\n");
  dot<BFloat16Like>(num_elements, iterations);

  return EXIT_SUCCESS;
}

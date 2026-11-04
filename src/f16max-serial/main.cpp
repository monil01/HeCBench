#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

// Store the original CUDA binary16 values, not unrounded float substitutes.
static uint16_t float_to_half(float x)
{
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  const uint16_t sign = (bits >> 16) & 0x8000;
  const unsigned exponent = (bits >> 23) & 0xff;
  const uint32_t fraction = bits & 0x7fffff;
  if (exponent == 255) return fraction ? 0x7fff : uint16_t(sign | 0x7c00);
  if (exponent >= 143) return sign | 0x7c00;
  if (exponent < 102) return sign;
  const unsigned shift = exponent < 113 ? 126 - exponent : 13;
  const uint32_t significand = exponent < 113 ? 0x800000 | fraction : fraction;
  uint32_t rounded = significand >> shift;
  const uint32_t remainder = significand & ((uint32_t(1) << shift) - 1);
  const uint32_t halfway = uint32_t(1) << (shift - 1);
  rounded += remainder > halfway || (remainder == halfway && (rounded & 1));
  if (exponent >= 113) rounded += (exponent - 112) << 10;
  return uint16_t(sign | rounded);
}

static float half_to_float(uint16_t bits)
{
  const uint32_t sign = uint32_t(bits & 0x8000) << 16;
  unsigned exponent = (bits >> 10) & 31;
  uint32_t fraction = bits & 1023, result;
  if (!exponent && fraction) {
    int unbiased = -14;
    while (!(fraction & 1024)) { fraction <<= 1; --unbiased; }
    result = sign | (uint32_t(unbiased + 127) << 23) | ((fraction & 1023) << 13);
  } else {
    result = sign | ((exponent == 31 ? 255 : exponent ? exponent + 112 : 0) << 23) |
             (fraction << 13);
  }
  float value;
  std::memcpy(&value, &result, sizeof(value));
  return value;
}

struct Half {
  uint16_t bits = 0;
  Half() = default;
  Half(float value) : bits(float_to_half(value)) {}
  operator float() const { return half_to_float(bits); }
};

struct alignas(4) Half2 {
  Half x;
  Half y;
};
static_assert(sizeof(Half) == 2 && sizeof(Half2) == 4, "packed binary16 lanes");

static Half half_max(Half a, Half b)
{
  // Original half_max selects an operand from the rounded subtraction sign.
  // Half NaN signs are unspecified by PTX; choose positive NaN locally.
  const Half difference(float(a) - float(b));
  return difference.bits & 0x8000 ? b : a;
}

static constexpr size_t SERIAL_SIZE = 1u << 20;

static void generate_input(std::vector<Half2>& a)
{
  for (size_t i = 0; i < a.size(); ++i) {
    a[i].x = static_cast<float>(rand() % 922021);
    a[i].y = static_cast<float>(rand() % 922021);
  }
}

static void hmax2(const std::vector<Half2>& a,
                  const std::vector<Half2>& b,
                  std::vector<Half2>& r)
{
  for (size_t i = 0; i < r.size(); ++i) {
    r[i].x = half_max(a[i].x, b[i].x);
    r[i].y = half_max(a[i].y, b[i].y);
  }
}

static void hmax_scalar(const std::vector<Half2>& a,
                        const std::vector<Half2>& b,
                        std::vector<Half2>& r)
{
  for (size_t i = 0; i < r.size(); ++i) {
    r[i].x = half_max(a[i].x, b[i].x);
    r[i].y = half_max(a[i].y, b[i].y);
  }
}

static bool verify(const std::vector<Half2>& a,
                   const std::vector<Half2>& b,
                   const std::vector<Half2>& r,
                   float tol)
{
  for (size_t i = 0; i < r.size(); ++i) {
    float x = std::max(a[i].x, b[i].x);
    float y = std::max(a[i].y, b[i].y);
    if (std::fabs(r[i].x - x) > tol || std::fabs(r[i].y - y) > tol) {
      return false;
    }
  }
  return true;
}

template <typename Fn>
static double time_repeated(Fn fn, int repeat)
{
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    fn();
  }
  auto end = std::chrono::steady_clock::now();
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return (ns * 1e-3) / repeat;
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = std::atoi(argv[1]);
  if (repeat <= 0) {
    std::fprintf(stderr, "repeat must be positive\n");
    return 1;
  }

  std::vector<Half2> a(SERIAL_SIZE);
  std::vector<Half2> b(SERIAL_SIZE);
  std::vector<Half2> r(SERIAL_SIZE);

  srand(123);
  generate_input(a);
  generate_input(b);

  hmax2(a, b, r);
  double us = time_repeated([&]() { hmax2(a, b, r); }, repeat);
  std::printf("Average kernel execution time %f (us)\n", us);
  bool ok = verify(a, b, r, 1e-2f);
  std::printf("fp16_hmax2 %s\n", ok ? "PASS" : "FAIL");

  hmax_scalar(a, b, r);
  us = time_repeated([&]() { hmax_scalar(a, b, r); }, repeat);
  std::printf("Average kernel execution time %f (us)\n", us);
  ok = verify(a, b, r, 1e-3f);
  std::printf("fp16_hmax %s\n", ok ? "PASS" : "FAIL");

  return ok ? 0 : 2;
}

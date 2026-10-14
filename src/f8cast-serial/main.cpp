#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <chrono>
#include <climits>
#include <cerrno>

static uint32_t bits(float x) { uint32_t u; std::memcpy(&u, &x, sizeof u); return u; }
static float from_bits(uint32_t u) { float x; std::memcpy(&x, &u, sizeof x); return x; }

static uint8_t e5m2(float f) {
  constexpr uint32_t inf = 255u << 23, max = 143u << 23, denorm = 134u << 23;
  uint32_t b = bits(f), sign = b & 0x80000000u;
  b ^= sign;
  uint8_t r;
  if (b >= max) r = b > inf ? 0x7f : 0x7c;
  else if (b < (113u << 23)) {
    b = bits(from_bits(b) + from_bits(denorm));
    r = static_cast<uint8_t>(b - denorm);
  } else {
    uint32_t odd = (b >> 21) & 1u;
    b += (uint32_t)(15 - 127) << 23;
    b += 0xfffffu + odd;
    r = static_cast<uint8_t>(b >> 21);
  }
  return static_cast<uint8_t>(r | (sign >> 24));
}

static uint8_t e4m3(float f) {
  constexpr uint32_t max = 1087u << 20, denorm = 141u << 23;
  uint32_t b = bits(f), sign = b & 0x80000000u;
  b ^= sign;
  uint8_t r;
  if (b >= max) r = 0x7f;
  else if (b < (121u << 23)) {
    b = bits(from_bits(b) + from_bits(denorm));
    r = static_cast<uint8_t>(b - denorm);
  } else {
    uint32_t odd = (b >> 20) & 1u;
    b += (uint32_t)(7 - 127) << 23;
    b += 0x7ffffu + odd;
    r = static_cast<uint8_t>(b >> 20);
  }
  return static_cast<uint8_t>(r | (sign >> 24));
}

// Portable model of __nv_cvt_float_to_fp8(..., __NV_SATFINITE, ...).
// Round the integer significand to nearest, with ties to an even code.
static uint8_t satfinite(float f, bool four) {
  uint32_t u = bits(f);
  unsigned sign = (u >> 24) & 128;
  unsigned exponent = (u >> 23) & 255;
  unsigned fraction = u & 0x7fffff;
  unsigned limit = four ? 126 : 123;
  if (exponent == 255)
    return fraction ? 127 : static_cast<uint8_t>(sign | limit);
  int m = four ? 3 : 2;
  int bias = four ? 7 : 15;
  int e = static_cast<int>(exponent) - 127 + bias;
  if (e > (four ? 15 : 30)) return static_cast<uint8_t>(sign | limit);
  unsigned significand = fraction | (exponent ? 0x800000 : 0);
  int shift = 23 - m + (e <= 0 ? 1 - e : 0);
  unsigned rounded = 0;
  if (shift < 32) {
    unsigned truncated = significand >> shift;
    unsigned remainder = significand & ((1u << shift) - 1);
    unsigned halfway = 1u << (shift - 1);
    rounded = truncated + (remainder > halfway ||
                           (remainder == halfway && (truncated & 1)));
  }
  unsigned code = e <= 0 ? rounded : ((e - 1) << m) + rounded;
  if (code > limit) code = limit;
  return static_cast<uint8_t>(sign | code);
}

// Keep each sweep observable, including repeats with identical input.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void sweep(bool four, bool intrinsic, const float *src,
                  uint8_t *dst, int n) {
  for (int i = 0; i < n; ++i)
    dst[i] = intrinsic ? satfinite(src[i], four) :
                        (four ? e4m3(src[i]) : e5m2(src[i]));
}

static bool native_match(const uint8_t *actual, const uint8_t *reference, int n) {
  for (int i = 0; i < n; ++i) {
    // Explicit two's-complement byte difference matches CUDA int8_t.
    int difference = (static_cast<int>(actual[i]) - reference[i]) & 255;
    if (difference >= 128) difference -= 256;
    if (std::abs(difference) > 1) return false;
  }
  return true;
}

static void convert(bool four, int n, int iters) {
  std::vector<float> src(n);
  std::mt19937 gen(19937);
  const float lo = four ? -448.f : -57344.f;
  const float hi = four ? 448.f : 57344.f;
  std::uniform_real_distribution<float> dist(lo, hi + 1.f);
  if (n > 0) src[0] = std::pow(2.f, four ? -6.f : -14.f);
  if (n > 1) src[1] = (four ? .875f : .75f) * src[0];
  if (n > 2) src[2] = std::pow(2.f, four ? -9.f : -16.f);
  if (n > 3) src[3] = four ? 448.f : 57344.f;
  if (n > 4) src[4] = four ? 449.f : 57345.f;
  if (n > 5) src[5] = INFINITY;
  if (n > 6) src[6] = -INFINITY;
  if (n > 7) src[7] = NAN;
  for (int i = 8; i < n; ++i) src[i] = dist(gen);
  std::vector<uint8_t> reference(n), actual(n);
  for (int rep = 0; rep < 30; ++rep) {
    sweep(four, false, src.data(), actual.data(), n);
    sweep(four, true, src.data(), actual.data(), n);
  }
  auto start = std::chrono::steady_clock::now();
  for (int rep = 0; rep < iters; ++rep)
    sweep(four, false, src.data(), actual.data(), n);
  double time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / iters;
  // CUDA prints a byte count under the historical size(GB) label.
  double size = (sizeof(float) + sizeof(uint8_t)) * static_cast<double>(n);
  std::printf("size(GB):%.2f, average time of reference (sec):%f, BW:%f\n", size, time, size / (time * 1e9));
  reference = actual; // Outside the timed region, like CUDA's result copy.
#ifdef DEBUG
  std::puts("Print the first 10 hex values:");
  for (int i = 0; i < n && i < 10; ++i) std::printf("%f -> %x\n", src[i], reference[i]);
#endif
  start = std::chrono::steady_clock::now();
  for (int rep = 0; rep < iters; ++rep)
    sweep(four, true, src.data(), actual.data(), n);
  time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / iters;
  std::printf("size(GB):%.2f, average time of intrinsic (sec):%f, BW:%f\n", size, time, size / (time * 1e9));
#ifdef DEBUG
  std::puts("Print the first 10 hex values:");
  for (int i = 0; i < n && i < 10; ++i) std::printf("%f -> %x\n", src[i], actual[i]);
#endif
  bool ok = native_match(actual.data(), reference.data(), n);
  std::puts(ok ? "PASS" : "FAIL");
}

int main(int argc, char **argv) {
  if (argc != 3) { std::fprintf(stderr, "Usage: %s <number of elements> <repeat>\n", argv[0]); return 1; }
  char *end;
  errno = 0;
  long count = std::strtol(argv[1], &end, 10);
  if (errno || *end || end == argv[1] || count < 8 || count > INT_MAX) return 1;
  long repeats = std::strtol(argv[2], &end, 10);
  if (errno || *end || end == argv[2] || repeats < 1 || repeats > INT_MAX) return 1;
  std::puts("float -> fp8 E4M3"); convert(true, count, repeats);
  std::puts("float -> fp8 E5M2"); convert(false, count, repeats);
  return 0; // Native CUDA returns success even when its comparison prints FAIL.
}

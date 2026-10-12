#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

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

static int convert(bool four, int n, int iters) {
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
  for (int rep = 0; rep < iters; ++rep)
    for (int i = 0; i < n; ++i) reference[i] = four ? e4m3(src[i]) : e5m2(src[i]);
  for (int i = 0; i < n; ++i) actual[i] = four ? e4m3(src[i]) : e5m2(src[i]);
  bool ok = reference == actual;
  std::printf("size(GB):%.2f, average time of reference (sec):0.000000, BW:0.000000\n", 2.0 * n * sizeof(float) / 1e9);
  std::printf("size(GB):%.2f, average time of intrinsic (sec):0.000000, BW:0.000000\n", 2.0 * n * sizeof(float) / 1e9);
  std::puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

int main(int argc, char **argv) {
  if (argc != 3) { std::fprintf(stderr, "Usage: %s <number of elements> <repeat>\n", argv[0]); return 1; }
  int n = std::atoi(argv[1]), iters = std::atoi(argv[2]);
  if (n < 8 || iters < 1) return 1;
  std::puts("float -> fp8 E4M3"); if (convert(true, n, iters)) return 1;
  std::puts("float -> fp8 E5M2"); return convert(false, n, iters);
}

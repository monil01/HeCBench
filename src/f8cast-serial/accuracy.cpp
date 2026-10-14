// Independent oracle: enumerate format values and minimize mathematical error.
// No conversion routine or float bit-rounding formula is used by the oracle.
#define main benchmark_main
#include "main.cpp"
#undef main
#include <limits>

static double value(unsigned code, bool four) {
  unsigned m = four ? 3 : 2;
  unsigned exponent = code >> m;
  unsigned fraction = code & ((1u << m) - 1);
  int bias = four ? 7 : 15;
  return std::ldexp(exponent ? 1.0 + std::ldexp(double(fraction), -int(m)) :
                              std::ldexp(double(fraction), -int(m)),
                    exponent ? int(exponent) - bias : 1 - bias);
}

static uint8_t oracle(float input, bool four, bool saturate) {
  unsigned sign = std::signbit(input) ? 128 : 0;
  if (std::isnan(input)) return saturate ? 127 : sign | 127;
  double x = std::fabs(double(input));
  unsigned limit = four ? 126 : 123;
  if (std::isinf(x)) return sign | (saturate ? limit : (four ? 127 : 124));
  if (!saturate && (four ? x > 464.0 : x >= 61440.0))
    return sign | (four ? 127 : 124);
  if (x >= value(limit, four)) return sign | limit;
  unsigned best = 0;
  double distance = x;
  for (unsigned code = 1; code <= limit; ++code) {
    double candidate = std::fabs(x - value(code, four));
    if (candidate < distance || (candidate == distance && !(code & 1))) {
      best = code;
      distance = candidate;
    }
  }
  return sign | best;
}

static unsigned long checked;
static bool test(float x, bool four) {
  uint8_t reference = four ? e4m3(x) : e5m2(x);
  uint8_t intrinsic = satfinite(x, four);
  uint8_t r = oracle(x, four, false), s = oracle(x, four, true);
  ++checked;
  if (reference != r || intrinsic != s) {
    std::printf("FAIL format=%s bits=%08x reference=%02x expected=%02x saturating=%02x expected=%02x\n",
                four ? "E4M3" : "E5M2", bits(x), reference, r, intrinsic, s);
    return false;
  }
  return true;
}

int main() {
  for (bool four : {true, false}) {
    unsigned limit = four ? 126 : 123;
    for (unsigned code = 0; code <= limit; ++code) {
      float x = value(code, four);
      for (float candidate : {x, std::nextafter(x, -INFINITY), std::nextafter(x, INFINITY)})
        if (!test(candidate, four) || !test(-candidate, four)) return 1;
      if (code < limit) {
        float midpoint = (value(code, four) + value(code + 1, four)) / 2;
        for (float candidate : {midpoint, std::nextafter(midpoint, -INFINITY), std::nextafter(midpoint, INFINITY)})
          if (!test(candidate, four) || !test(-candidate, four)) return 1;
      }
    }
    float overflow = four ? 464 : 61440;
    for (float x : {0.f, -0.f, overflow, std::nextafter(overflow, -INFINITY),
                    std::nextafter(overflow, INFINITY), INFINITY,
                    std::numeric_limits<float>::max(), std::numeric_limits<float>::denorm_min()})
      if (!test(x, four) || !test(-x, four)) return 1;
    for (uint32_t u : {0x7f800001u, 0x7fc00000u, 0x7fffffffu,
                       0xff800001u, 0xffc00000u, 0xffffffffu})
      if (!test(from_bits(u), four)) return 1;
    std::mt19937 generator(19937);
    std::uniform_real_distribution<float> distribution(four ? -448.f : -57344.f,
                                                       four ? 449.f : 57345.f);
    for (unsigned i = 0; i < 1000000; ++i) {
      if (!test(from_bits(generator()), four)) return 1;
      if (i < 32768 && !test(distribution(generator), four)) return 1;
    }
    // An array sweep must convert every nonuniform element, including tails.
    float input[259]; uint8_t r[259], s[259];
    for (unsigned i = 0; i < 259; ++i) input[i] = distribution(generator);
    input[0] = INFINITY; input[258] = -INFINITY;
    sweep(four, false, input, r, 259); sweep(four, true, input, s, 259);
    for (unsigned i = 0; i < 259; ++i)
      if (r[i] != oracle(input[i], four, false) || s[i] != oracle(input[i], four, true)) {
        std::printf("FAIL array format=%d index=%u\n", four, i); return 1;
      }
    int difference = (int(s[0]) - r[0]) & 255;
    if (difference >= 128) difference -= 256;
    if (difference != -1 || !native_match(s, r, 259)) {
      std::printf("FAIL infinity format=%d difference=%d\n", four, difference); return 1;
    }
    s[258] = static_cast<uint8_t>(r[258] + 2);
    if (native_match(s, r, 259)) { std::puts("FAIL missed native mismatch at tail"); return 1; }
    uint8_t a = 0, b = 255;
    if (!native_match(&a, &b, 1)) return 1;
    b = 128;
    if (native_match(&a, &b, 1)) return 1;
  }
  std::printf("PASS independent FP8 oracle: %lu inputs, exact bytes; both array kernels and native infinity check\n", checked);
  return 0;
}

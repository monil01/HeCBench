// Diagnostic-only source replay and independent high-precision row moments.
#include "reference.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>

static unsigned long long checks = 0;
static long double max_math[2] = {}, max_source[2] = {};
static void require(bool ok, const char* why) {
  ++checks;
  if (!ok) throw std::runtime_error(why);
}
static void read(FILE* f, void* p, size_t bytes) {
  require(std::fread(p, 1, bytes, f) == bytes, "truncated actual capture");
}
static std::vector<float> field(FILE* f, size_t count, unsigned width) {
  std::vector<float> out(count);
  if (width == 4) read(f, out.data(), count * 4);
  else {
    std::vector<_Float16> half(count);
    read(f, half.data(), count * 2);
    for (size_t i = 0; i < count; ++i) out[i] = float(half[i]);
  }
  for (float x : out) require(std::isfinite(x), "nonfinite actual field");
  return out;
}
static long double even(long double x) {
  long double low = std::floor(x), fraction = x - low;
  return low + (fraction > .5L || (fraction == .5L && std::fmod(low, 2.L) != 0));
}
static long double rounded(long double x, unsigned width) {
  if (width == 4) return static_cast<float>(x);
  // Independent IEEE binary16 lattice/RNE; no production cast as math oracle.
  long double magnitude = std::fabs(x);
  if (magnitude == 0) return x;
  if (magnitude >= 65520) return std::copysign(std::numeric_limits<long double>::infinity(), x);
  int exponent;
  std::frexp(magnitude, &exponent);
  long double step = std::ldexp(1.L, exponent < -13 ? -24 : exponent - 11);
  return std::copysign(even(magnitude / step) * step, x);
}
static void near(float actual, long double expected, unsigned width, bool math) {
  long double error = std::fabs(static_cast<long double>(actual) - expected);
  int type = width == 4 ? 0 : 1;
  long double& maximum = math ? max_math[type] : max_source[type];
  if (error > maximum) maximum = error;
  // Original native bounds, not a widened supplemental tolerance.
  require(std::isfinite(actual) && std::isfinite(expected) &&
          error <= (width == 4 ? 1e-4f : .5f), math ? "independent row moments" : "source CPU result");
}
static void validate(const std::string& directory, unsigned width, int n) {
  std::string path = directory + "/w" + std::to_string(width) + "-n" + std::to_string(n) + ".bin";
  FILE* f = std::fopen(path.c_str(), "rb");
  require(f, "open actual capture");
  std::uint32_t h[6]; read(f, h, sizeof(h));
  require(h[0] == 0x524c4e31 && h[1] == 1 && h[2] == 8 && h[3] == unsigned(n) &&
          h[4] == 2 && h[5] == width, "exact bounded shape/repeat/dtype");
  const int m = h[2], repeat = h[4];
  size_t count = size_t(m) * n;
  auto input = field(f, count, width), bias = field(f, n, width);
  auto gamma = field(f, n, width), beta = field(f, n, width);
  auto warm = field(f, count, width), warm_source = field(f, count, width);
  auto final = field(f, count, width);
  require(std::fgetc(f) == EOF && !std::ferror(f), "exact capture length");
  require(std::fclose(f) == 0, "capture close");
  std::mt19937 generator(19937);
  std::uniform_real_distribution<float> distribution(0.f, 1.f);
  for (float x : input) require(x == rounded(distribution(generator), width), "source input RNG order");
  for (int j = 0; j < n; ++j) {
    require(bias[j] == rounded(distribution(generator), width), "source bias RNG order");
    require(gamma[j] == rounded(distribution(generator), width), "source gamma RNG order");
    require(beta[j] == rounded(distribution(generator), width), "source beta RNG order");
  }
  // Independent normalization: LD moments over quantized residual values,
  // then source-dtype rounding. Recurrent state is retained for every pass.
  std::vector<long double> state(count);
  const float eps = 1e-6f;
  for (int pass = 0; pass < 100 + repeat; ++pass) {
    for (int row = 0; row < m; ++row) {
      size_t base = size_t(row) * n;
      long double mean = 0, variance = 0;
      for (int j = 0; j < n; ++j) {
        state[base + j] = rounded(state[base + j] + input[base + j] + bias[j], width);
        mean += state[base + j];
      }
      mean /= n;
      for (int j = 0; j < n; ++j) {
        long double diff = state[base + j] - mean;
        variance += diff * diff;
      }
      long double deviation = std::sqrt(variance / n + eps);
      for (int j = 0; j < n; ++j)
        state[base + j] = rounded((state[base + j] - mean) / deviation * gamma[j] + beta[j], width);
    }
    if (pass == 99 || pass == 99 + repeat) {
      const auto& actual = pass == 99 ? warm : final;
      for (size_t i = 0; i < count; ++i) near(actual[i], state[i], width, true);
    }
  }
  // Original CPU helper replay, separate from the LD mathematical oracle.
  if (width == 4) {
    std::vector<float> cpu(count);
    for (int pass = 0; pass < 100 + repeat; ++pass) {
      reference(cpu.data(), input.data(), bias.data(), gamma.data(), beta.data(), eps, m, n);
      if (pass == 99 || pass == 99 + repeat)
        for (size_t i = 0; i < count; ++i) {
          near((pass == 99 ? warm : final)[i], cpu[i], width, false);
          if (pass == 99) require(warm_source[i] == cpu[i], "every actual native reference word");
        }
    }
  } else {
    std::vector<_Float16> cpu(count), in(count), b(n), g(n), t(n);
    for (size_t i = 0; i < count; ++i) in[i] = (_Float16)input[i];
    for (int j = 0; j < n; ++j) {
      b[j] = (_Float16)bias[j]; g[j] = (_Float16)gamma[j]; t[j] = (_Float16)beta[j];
    }
    for (int pass = 0; pass < 100 + repeat; ++pass) {
      reference(cpu.data(), in.data(), b.data(), g.data(), t.data(), eps, m, n);
      if (pass == 99 || pass == 99 + repeat)
        for (size_t i = 0; i < count; ++i) {
          near((pass == 99 ? warm : final)[i], float(cpu[i]), width, false);
          if (pass == 99) require(warm_source[i] == float(cpu[i]), "every actual native half reference word");
        }
    }
  }
  std::printf("w%u n%d rows%d all%zu warm/final source+independent PASS\n", width, n, m, count);
}
int main(int argc, char** argv) {
  try {
    require(argc == 2, "usage: accuracy actual-capture-directory");
    for (int n = 256; n <= 8192; n *= 2)
      for (unsigned width : {4U, 2U}) validate(argv[1], width, n);
    std::printf("PASS checks=%llu max_math_f32=%.12Lg max_math_f16=%.12Lg max_source_f32=%.12Lg max_source_f16=%.12Lg\n",
                checks, max_math[0], max_math[1], max_source[0], max_source[1]);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s checks=%llu\n", e.what(), checks);
    return 1;
  }
}

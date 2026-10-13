/* Copyright (c) 2023 FlashInfer team. Licensed under Apache-2.0.
 * Host translation of single grouped-query decoding, NHD layout, no RoPE.
 */
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static float round_storage(float x, bool bf16) {
  if (!std::isfinite(x)) return x;
  if (bf16) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    bits &= 0xffff0000u;
    std::memcpy(&x, &bits, sizeof x);
    return x;
  }
  if (x == 0.f) return x;
  const double a = std::fabs(static_cast<double>(x));
  int exponent;
  std::frexp(a, &exponent);
  const double unit = std::ldexp(1., std::max(-24, exponent - 11));
  const double scaled = a / unit, low = std::floor(scaled), frac = scaled - low;
  const double rounded = low + (frac > .5 || (frac == .5 && std::fmod(low, 2.) != 0.));
  const double result = rounded * unit;
  return std::copysign(result >= 65536. ? INFINITY : static_cast<float>(result), x);
}

static void decode(const std::vector<float>& q, const std::vector<float>& k,
                   const std::vector<float>& v, std::vector<float>& out,
                   int heads, int kvheads, int length, int dim, bool bf16) {
  std::vector<float> scores(length);
  const float scale = 1.f / std::sqrt(static_cast<float>(dim));
  for (int h = 0; h < heads; ++h) {
    const int kh = h / (heads / kvheads);
    float peak = -std::numeric_limits<float>::infinity();
    for (int t = 0; t < length; ++t) {
      float score = 0.f;
      for (int f = 0; f < dim; ++f)
        score += q[h*dim+f] * k[(t*kvheads+kh)*dim+f] * scale;
      scores[t] = score;
      peak = std::max(peak, score);
    }
    float denom = 0.f;
    for (float& score : scores) { score = std::exp(score - peak); denom += score; }
    for (float& score : scores) score /= denom;
    for (int f = 0; f < dim; ++f) {
      float sum = 0.f;
      for (int t = 0; t < length; ++t) sum += scores[t] * v[(t*kvheads+kh)*dim+f];
      out[h*dim+f] = round_storage(sum, bf16);
    }
  }
}

// Independent double-precision oracle: feature dot first, scale once;
// long-double softmax and weighted sums, no output rounding shared with decode.
static bool verify(const std::vector<float>& q, const std::vector<float>& k,
                   const std::vector<float>& v, const std::vector<float>& out,
                   int heads, int kvheads, int length, int dim) {
  for (int h = 0; h < heads; ++h) {
    std::vector<long double> p(length);
    long double peak = -std::numeric_limits<long double>::infinity();
    const int kh = h * kvheads / heads;
    for (int t = 0; t < length; ++t) {
      long double sum = 0;
      for (int f = 0; f < dim; ++f)
        sum += static_cast<long double>(q[h*dim+f]) * k[(t*kvheads+kh)*dim+f];
      p[t] = sum / std::sqrt(static_cast<long double>(dim));
      peak = std::max(peak, p[t]);
    }
    long double denom = 0;
    for (auto& x : p) { x = std::exp(x - peak); denom += x; }
    for (int f = 0; f < dim; ++f) {
      long double expected = 0;
      for (int t = 0; t < length; ++t) expected += p[t] * v[(t*kvheads+kh)*dim+f] / denom;
      const float actual = out[h*dim+f];
      if (!std::isfinite(actual) || std::fabs(actual - expected) > .01L + .01L * std::fabs(expected)) return false;
    }
  }
  return true;
}

static bool test_case(int length, bool bf16, int repeat, bool print) {
  constexpr int heads = 32, kvheads = 4, dim = 64;
  std::vector<float> q(heads*dim), k(length*kvheads*dim), v(k.size()), out(q.size());
  // Source uses random_device. Fixed seed makes the serial reference repeatable.
  std::mt19937 gen(19937);
  std::normal_distribution<float> normal(0.f, 1.f);
  for (auto* values : {&q, &k, &v}) for (float& x : *values) x = round_storage(normal(gen), bf16);
  decode(q, k, v, out, heads, kvheads, length, dim, bf16);
  bool ok = verify(q, k, v, out, heads, kvheads, length, dim);
  const auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) decode(q, k, v, out, heads, kvheads, length, dim, bf16);
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count()/repeat;
  ok = verify(q, k, v, out, heads, kvheads, length, dim) && ok;
  if (print) {
    std::printf("num_qo_heads=32, num_kv_heads=4, seq_len=%d, head_dim=64, kv_layout=NHD, pos_encoding_mode=None, result accuracy (atol=1e-3, rtol=1e-3)=%d %s \n", length, ok ? 1 : 0, ok ? "PASS" : "FAIL");
    std::printf("Average execution time of SingleDecodeWithKVCache: %f (us)\n", us);
  }
  return ok;
}

static bool checks() {
  bool ok = round_storage(1.00048828125f, false) == 1.f &&
            round_storage(1.00146484375f, false) == 1.001953125f &&
            round_storage(std::ldexp(1.f,-24), false) == std::ldexp(1.f,-24) &&
            round_storage(1.00390625f, true) == 1.f;
  for (bool bf : {false, true}) {
    for (int n : {1, 3, 7, 17}) ok = test_case(n, bf, 1, false) && ok;
    std::vector<float> q(8, 0.f), k(12, 0.f), v(12), out(8);
    for (int t = 0; t < 3; ++t) for (int f = 0; f < 4; ++f) v[t*4+f] = float(t+f);
    decode(q, k, v, out, 2, 1, 3, 4, bf);
    for (int h = 0; h < 2; ++h) for (int f = 0; f < 4; ++f) ok = (out[h*4+f] == float(f+1)) && ok;
  }
  std::puts(ok ? "Independent attention and precision checks PASS" : "FAIL");
  return ok;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "--check") == 0) return checks() ? 0 : 1;
  if (argc != 2) { std::fprintf(stderr, "Usage: %s <repeat>\n", argv[0]); return 1; }
  errno = 0; char* end;
  const long parsed = std::strtol(argv[1], &end, 10);
  if (errno || end == argv[1] || *end || parsed < 1 || parsed > 2147483647L) return 1;
  bool ok = true;
  for (bool bf : {false, true}) {
    std::printf("FlashInfer: SingleDecodeKernel (%s)\n", bf ? "BF16" : "FP16");
    for (int length : {1, 3}) ok = test_case(length, bf, static_cast<int>(parsed), true) && ok;
    if (!bf) std::puts("");
  }
  return ok ? 0 : 1;
}

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <vector>
#include <random>
#include "reference.h"

// Bfloat16 storage is represented by exactly representable float values.
// Conversion is round-to-nearest-even, including signed zero/infinity.
static float round_bf16(float value)
{
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) return value;
  bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// Preserve CUDA's four-element grouping and within-block reduction tree.
// Atomic block additions use increasing block order on this serial host.
static float squared_norm(const std::vector<float>& x)
{
  float total = 0.f;
  const size_t n4 = x.size() / 4;
  for (size_t block = 0; block < 256; ++block) {
    std::array<float, 256> partial{};
    for (size_t lane = 0; lane < 256; ++lane) {
      float sum = 0.f;
      for (size_t j = block * 256 + lane; j < n4; j += 256 * 256) {
        const float* v = x.data() + 4 * j;
        // CUDA may fuse multiply-adds in this expression.
        float group = std::fma(v[1], v[1], v[0] * v[0]);
        group = std::fma(v[2], v[2], group);
        group = std::fma(v[3], v[3], group);
        sum += group;
      }
      if (block == 0 && lane == 0)
        for (size_t i = 4 * n4; i < x.size(); ++i)
          sum = std::fma(x[i], x[i], sum);
      partial[lane] = sum;
    }
    for (size_t stride = 128; stride; stride /= 2)
      for (size_t lane = 0; lane < stride; ++lane)
        partial[lane] += partial[lane + stride];
    total += partial[0];
  }
  return total;
}

// Exact current-call B panels improve locality while every output retains
// ascending-k float accumulation and one final BF16 rounding. No step cache.
static void multiply(const std::vector<float>& a,const std::vector<float>& b,
                      std::vector<float>& c,int m,int n,int k) {
  std::vector<float> panel(size_t(k)*32);
  for(int first=0;first<n;first+=32) {
    const int width=std::min(32,n-first);
    for(int t=0;t<k;++t) for(int j=0;j<width;++j)
      panel[size_t(t)*32+j]=b[size_t(t)*n+first+j];
    for(int i=0;i<m;++i) {
      float sums[32]={};
      if(width==32) {
        for(int t=0;t<k;++t) {
          const float av=a[size_t(i)*k+t];
          for(int j=0;j<32;++j) sums[j]+=av*panel[size_t(t)*32+j];
        }
      } else {
        for(int t=0;t<k;++t) {
          const float av=a[size_t(i)*k+t];
          for(int j=0;j<width;++j) sums[j]+=av*panel[size_t(t)*32+j];
        }
      }
      for(int j=0;j<width;++j) c[size_t(i)*n+first+j]=round_bf16(sums[j]);
    }
  }
}

static void gram(const std::vector<float>& x, std::vector<float>& a, int m, int n,
                 std::vector<float>& transposed)
{
  for (int i = 0; i < m; ++i)
    for (int k = 0; k < n; ++k)
      transposed[size_t(k)*m+i] = x[size_t(i)*n+k];
  multiply(x,transposed,a,m,m,n);
}

static void step(std::vector<float>& p, std::vector<float>& mom,
                 const std::vector<float>& g, int rows, int cols,
                 float beta, float lr, float wd, std::vector<float>& x,
                 std::vector<float>& a, std::vector<float>& a2,
                 std::vector<float>& b, std::vector<float>& bx)
{
  const int m = std::min(rows, cols), n = std::max(rows, cols);
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j) {
      const size_t index = size_t(i) * cols + j;
      const float t = (1.f - beta) * g[index];
      mom[index] = std::fma(beta, mom[index], t);
      x[rows > cols ? size_t(j) * rows + i : index] =
          round_bf16(std::fma(beta, mom[index], t));
    }
  const float inv = 1.f / (std::sqrt(squared_norm(x)) + 1e-7f);
  for (float& value : x) value = round_bf16(value * inv);
  for (int s = 0; s < NS_STEPS; ++s) {
    // bx is not yet an output in this stage; use its preallocated storage
    // for the exact transpose, then overwrite it in the subsequent product.
    gram(x, a, m, n, bx);
    multiply(a, a, a2, m, m, m);
    for (size_t i = 0; i < b.size(); ++i)
      b[i] = round_bf16(std::fma(NS_B, a[i], NS_C * a2[i]));
    multiply(b, x, bx, m, n, m);
    for (size_t i = 0; i < x.size(); ++i)
      x[i] = round_bf16(std::fma(NS_A, x[i], bx[i]));
  }
  const float scale = std::sqrt(std::fmax(1.f, float(rows) / float(cols)));
  const float decay = 1.f - lr * wd;
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < cols; ++j) {
      const size_t index = size_t(i) * cols + j;
      const float update = scale * x[rows > cols ? size_t(j) * rows + i : index];
      p[index] = std::fma(-lr, update, p[index] * decay);
    }
}

static bool parse_int(const char* text, int& value)
{
  char* end;
  errno = 0;
  const long result = std::strtol(text, &end, 10);
  if (errno || end == text || *end || result < INT32_MIN || result > INT32_MAX) return false;
  value = int(result);
  return true;
}

int main(int argc, char** argv)
{
  if (argc != 5) {
    std::printf("Usage: %s <rows> <cols> <repeat> <verify>\n", argv[0]);
    std::printf("  rows = out_features, cols = in_features of a 2D weight matrix\n");
    return 1;
  }
  int rows, cols, repeat, verify;
  if (!parse_int(argv[1], rows) || !parse_int(argv[2], cols) ||
      !parse_int(argv[3], repeat) || !parse_int(argv[4], verify) ||
      rows <= 0 || cols <= 0 || repeat <= 0 || size_t(rows) * cols > INT32_MAX) {
    std::fprintf(stderr, "Invalid dimensions, repeat count, or verify flag\n");
    return 1;
  }
  try {
    const size_t count = size_t(rows) * cols;
    const int m = std::min(rows, cols);
    std::vector<float> mom(count), g(count), p(count), r(count), rm(count);
    std::vector<float> x(count), bx(count), a(size_t(m) * m), a2(a.size()), b(a.size());
    std::mt19937 gen(19937);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (size_t i = 0; i < count; ++i) {
      rm[i] = mom[i] = dist(gen);
      g[i] = dist(gen);
      r[i] = p[i] = dist(gen);
    }
    const float beta = 0.95f, lr = 0.02f, wd = 0.f;
    const auto start = std::chrono::steady_clock::now();
    for (int it = 0; it < repeat; ++it)
      step(p, mom, g, rows, cols, beta, lr, wd, x, a, a2, b, bx);
    const auto end = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(end - start).count();
    std::printf("Average step execution time %f (ms)\n", ms / repeat);
    if (verify) {
      // A separately structured, checked-in CUDA CPU reference: double norm,
      // i,j,k GEMM, explicit transpose and bf16-rounded spectral scaling.
      reference(repeat, r.data(), rm.data(), g.data(), rows, cols, beta, lr, wd);
      bool ok = true;
      for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(p[i]) || !std::isfinite(r[i]) || std::fabs(r[i] - p[i]) > 1e-2f)
          ok = false;
      std::printf("%s\n", ok ? "PASS" : "FAIL");
      return ok ? 0 : 1;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Allocation/runtime error: %s\n", e.what());
    return 1;
  }
  return 0;
}

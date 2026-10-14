#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "oracle.h"
#include "source_fp32.h"

static void naive(const std::vector<float>& w, const std::vector<float>& k,
                  std::vector<float>& out, int B, int C, int T, float eps) {
  for (int b = 0; b < B; ++b) for (int c = 0; c < C; ++c)
    for (int t = 0; t < T; ++t) {
      float s = eps;
      for (int u = 0; u <= t; ++u) s = std::fma(w[c*T + (T-1)-(t-u)], k[(b*C+c)*T + u], s);
      out[(b*C+c)*T + t] = s;
    }
}

static void padded_conv(const std::vector<float>& w, const std::vector<float>& k,
                        std::vector<float>& out, int B, int C, int T, float eps) {
  for (int b = 0; b < B; ++b) for (int c = 0; c < C; ++c)
    for (int t = 0; t < T; ++t) {
      float s = eps;
      for (int q = 0; q < T; ++q) { int u = t - (T-1) + q; if (u >= 0 && u < T) s += w[c*T + q] * k[(b*C+c)*T + u]; }
      out[(b*C+c)*T + t] = s;
    }
}

static void backward(const std::vector<float>& w, const std::vector<float>& k,
                     const std::vector<float>& y, int B, int C, int T,
                     std::vector<float>& dw, std::vector<float>& dk) {
  std::vector<float> g(y.size()), batch_dw(k.size());
  for (size_t i = 0; i < y.size(); ++i) {
    float h = std::tanh(y[i]);
    g[i] = 2.f*y[i] - (1.f-h*h);
  }
  dw.assign(w.size(), 0.f);
  dk.resize(k.size());
  for (int b = 0; b < B; ++b) for (int c = 0; c < C; ++c) {
    const size_t base = (size_t(b)*C+c)*T;
    // CUDA gw lane q: sum_u k[u]*g[T-1-q+u].
    for (int q = 0; q < T; ++q) {
      float s = 0.f;
      for (int u = 0; u <= q; ++u) s = std::fma(g[base+T-1-q+u], k[base+u], s);
      batch_dw[base+q] = s;
    }
    // CUDA gk lane u: sum_q w[q]*g[T-1+u-q].
    for (int u = 0; u < T; ++u) {
      float s = 0.f;
      // Source common four-lane loop precedes the lane-specific lower tails.
      const int anchor = (u/4)*4;
      for (int q = anchor+3; q < T; ++q)
        s = std::fma(g[base+T-1+u-q], w[c*T+q], s);
      for (int q = u; q < anchor+3 && q < T; ++q)
        s = std::fma(g[base+T-1+u-q], w[c*T+q], s);
      dk[base+u] = s;
    }
  }
  // TimeX.backward returns gw.sum(dim=0).
  for (size_t q = 0; q < w.size(); ++q) {
    float s = 0.f;
    for (int b = 0; b < B; ++b) s += batch_dw[b*w.size()+q];
    dw[q] = s;
  }
}

static bool compare(const char* label, const std::vector<double>& reference,
                    const std::vector<float>& actual) {
  bool ok = reference.size() == actual.size();
  double error2 = 0, base2 = 0, max_error = 0;
  size_t bad = 0;
  for (size_t i = 0; i < reference.size() && i < actual.size(); ++i) {
    const double e = std::fabs(reference[i]-actual[i]);
    if (!std::isfinite(actual[i]) || !std::isfinite(reference[i]) ||
        e > 1e-8 + 1e-5*std::fabs(reference[i])) {
      ok = false;
      if (bad<3) std::printf("  %s mismatch[%zu]: expected=%.12g actual=%.12g abs_error=%.9g bound=%.9g\n",
                            label,i,reference[i],double(actual[i]),e,1e-8+1e-5*std::fabs(reference[i]));
      ++bad;
    }
    error2 += e*e; base2 += reference[i]*reference[i];
    max_error = std::fmax(max_error, e);
  }
  std::printf("--> %s correct = %s, err ratio = %.9g, max error = %.9g, failures = %zu\n",
              label, ok ? "True" : "False", base2 ? std::sqrt(error2/base2) : std::sqrt(error2), max_error, bad);
  return ok;
}

static bool toy_check() {
  constexpr int B = 3, C = 5, T = 11; constexpr float eps = .1f;
  std::mt19937 gen(42); std::uniform_real_distribution<float> d(0.f, 1.f);
  std::vector<float> w(C*T), k(B*C*T), a(B*C*T), b(B*C*T);
  for (float& x : w) x = d(gen);
  for (float& x : k) x = d(gen);
  naive(w, k, a, B, C, T, eps); padded_conv(w, k, b, B, C, T, eps);
  float max_err = 0.f; for (size_t i = 0; i < a.size(); ++i) max_err = std::fmax(max_err, std::fabs(a[i]-b[i]));
  std::printf("TimeX forward check: max error %.8g\n", max_err);
  std::puts(max_err <= 1e-5f ? "PASS" : "FAIL");
  return max_err <= 1e-5f;
}

static float loss_value(const std::vector<float>& y) {
  // Source Tensor.sum is FP32 with a tree/backend-dependent order. Keep a
  // deterministic FP32 tree; a long left fold loses small terms at full size.
  std::vector<float> terms(y.size());
  for (size_t i=0; i<y.size(); ++i) terms[i]=y[i]*y[i]-std::tanh(y[i]);
  size_t n=terms.size();
  while (n>1) {
    for (size_t i=0; i<n/2; ++i) terms[i]=terms[2*i]+terms[2*i+1];
    if (n%2) terms[n/2]=terms[n-1];
    n=(n+1)/2;
  }
  return n ? terms[0] : 0.f;
}

static bool compare_fp32(const char* label, const std::vector<float>& reference,
                         const std::vector<float>& actual) {
  const std::vector<double> promoted(reference.begin(),reference.end());
  return compare(label,promoted,actual);
}

#ifndef DWCONV1D_TEST
int main(int argc, char** argv) {
  if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--inject-failure") != 0)) {
    std::fprintf(stderr, "Usage: %s [--inject-failure]\n", argv[0]);
    return 2;
  }
  if (!toy_check()) return 1;
  constexpr int B = 32, C = 768, T = 768;
  constexpr float eps = .1f;
  std::mt19937 gen(42);
  std::uniform_real_distribution<float> d(0.f, 1.f);
  std::vector<float> w(C*T), k(size_t(B)*C*T), y(k.size()), dw, dk;
  for (float& x : w) x = d(gen);
  for (float& x : k) x = d(gen);
  std::vector<double> ry, rw, rk;
  std::vector<float> sy, sw, sk;
  float source_loss;
  std::puts("Independent host oracle: B=32 C=768 T=768 eps=0.1 seed=42");
  std::fflush(stdout);
  oracle(w, k, B, C, T, eps, ry, rw, rk);
  source_fp32(w,k,B,C,T,eps,sy,sw,sk,source_loss);
  bool ok = true;
  for (int run = 0; run < 3; ++run) {
    std::printf("%s %d\n", run < 2 ? "Host warmup" : "Host benchmark", run+1);
    const auto start = std::chrono::steady_clock::now();
    naive(w, k, y, B, C, T, eps);
    const auto middle = std::chrono::steady_clock::now();
    const float loss = loss_value(y);
    const auto backward_start = std::chrono::steady_clock::now();
    backward(w, k, y, B, C, T, dw, dk);
    const auto end = std::chrono::steady_clock::now();
    if (argc == 2 && run == 0) y[0] += 1.f;
    ok = compare_fp32("fwd source FP32", sy, y) && ok;
    ok = compare_fp32("bwd gradW source FP32", sw, dw) && ok;
    ok = compare_fp32("bwd gradK source FP32", sk, dk) && ok;
    compare("diagnostic fwd vs double",ry,y);
    compare("diagnostic gradW vs double",rw,dw);
    compare("diagnostic gradK vs double",rk,dk);
    const bool loss_ok = std::isfinite(loss) &&
        std::fabs(double(loss)-source_loss) <= 1e-8 + 1e-5*std::fabs(double(source_loss));
    ok = loss_ok && ok;
    std::printf("Loss = %.12g; loss correct = %s\n", loss, loss_ok ? "True" : "False");
    std::printf("Host forward: %.3f ms; Host backward: %.3f ms\n",
                std::chrono::duration<double, std::milli>(middle-start).count(),
                std::chrono::duration<double, std::milli>(end-backward_start).count());
    std::fflush(stdout);
  }
  std::puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
#endif

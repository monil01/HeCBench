#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static void naive(const std::vector<float>& w, const std::vector<float>& k,
                  std::vector<float>& out, int B, int C, int T, float eps) {
  for (int b = 0; b < B; ++b) for (int c = 0; c < C; ++c)
    for (int t = 0; t < T; ++t) {
      float s = eps;
      for (int u = 0; u <= t; ++u) s += w[c*T + (T-1)-(t-u)] * k[(b*C+c)*T + u];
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

int main() {
  constexpr int B = 3, C = 5, T = 11; constexpr float eps = .1f;
  std::mt19937 gen(42); std::uniform_real_distribution<float> d(0.f, 1.f);
  std::vector<float> w(C*T), k(B*C*T), a(B*C*T), b(B*C*T);
  for (float& x : w) x = d(gen);
  for (float& x : k) x = d(gen);
  naive(w, k, a, B, C, T, eps); padded_conv(w, k, b, B, C, T, eps);
  float max_err = 0.f; for (size_t i = 0; i < a.size(); ++i) max_err = std::fmax(max_err, std::fabs(a[i]-b[i]));
  std::printf("TimeX forward check: max error %.8g\n", max_err);
  std::puts(max_err <= 1e-5f ? "PASS" : "FAIL");
  return max_err <= 1e-5f ? 0 : 1;
}

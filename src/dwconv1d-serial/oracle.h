#ifndef DWCONV1D_ORACLE_H
#define DWCONV1D_ORACLE_H
#include <cmath>
#include <vector>

// Independent Jacobian construction: scatter each input/lag contribution
// into the padded convolution output, then apply the loss chain rule.
static void oracle(const std::vector<float>& w, const std::vector<float>& k,
                   int B, int C, int T, double eps,
                   std::vector<double>& y, std::vector<double>& dw,
                   std::vector<double>& dk) {
  y.assign(k.size(), eps);
  dw.assign(w.size(), 0.0);
  dk.assign(k.size(), 0.0);
  for (int b = 0; b < B; ++b) for (int c = 0; c < C; ++c) {
    const size_t base = (size_t(b)*C+c)*T;
    for (int u = 0; u < T; ++u)
      for (int lag = 0; u+lag < T; ++lag)
        y[base+u+lag] += double(k[base+u])*w[c*T+T-1-lag];
    std::vector<double> g(T);
    for (int t = 0; t < T; ++t) {
      const double h = std::tanh(y[base+t]);
      g[t] = 2*y[base+t] - (1-h*h);
    }
    for (int u = 0; u < T; ++u)
      for (int lag = 0; u+lag < T; ++lag) {
        const size_t q = c*T+T-1-lag;
        dw[q] += double(k[base+u])*g[u+lag];
        dk[base+u] += double(w[q])*g[u+lag];
      }
  }
}
#endif

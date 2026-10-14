// Include the production helpers to test them, but keep its entry point separate.
#define main benchmark_main
#include "main.cpp"
#undef main

int main()
{
  bool ok = true;
  // Analytically known bf16 halfway cases: the retained low bit is even.
  ok &= round_bf16(1.f + 1.f / 256.f) == 1.f;
  ok &= round_bf16(1.f + 3.f / 256.f) == 1.f + 1.f / 64.f;
  ok &= round_bf16(-1.f - 1.f / 256.f) == -1.f;
  ok &= std::signbit(round_bf16(-0.f));
  float max_error = 0.f, max_momentum_error = 0.f;
  const int shapes[][2] = {{1,1}, {1,9}, {9,1}, {3,5}, {5,3}, {7,7},
                          {33,7}, {7,33}, {64,96}, {96,64}};
  for (const auto& shape : shapes) {
    const int rows = shape[0], cols = shape[1], m = std::min(rows, cols);
    const size_t count = size_t(rows) * cols;
    std::vector<float> p(count), mom(count), g(count);
    std::mt19937 generator(19937);
    std::uniform_real_distribution<float> distribution(-1.f, 1.f);
    for (size_t i = 0; i < count; ++i) {
      mom[i] = distribution(generator);
      g[i] = distribution(generator);
      p[i] = distribution(generator);
    }
    auto expected = p, expected_mom = mom;
    std::vector<float> x(count), bx(count), a(size_t(m)*m), a2(a.size()), b(a.size());
    // Nonzero decay covers the full parameter update, beyond CLI's wd=0.
    for (int it = 0; it < 10; ++it)
      step(p, mom, g, rows, cols, .95f, .02f, .1f, x, a, a2, b, bx);
    reference(10, expected.data(), expected_mom.data(), g.data(), rows, cols,
              .95f, .02f, .1f);
    for (size_t i = 0; i < count; ++i) {
      const float error = std::fabs(p[i] - expected[i]);
      const float momentum_error = std::fabs(mom[i] - expected_mom[i]);
      max_error = std::max(max_error, error);
      max_momentum_error = std::max(max_momentum_error, momentum_error);
      ok &= std::isfinite(p[i]) && std::isfinite(expected[i]) &&
            error <= 1e-2f && momentum_error <= 1e-6f;
    }
    // Independent analytical case: zero momentum/gradient => X=0 at every
    // stage; the only effect on p is multiplicative weight decay.
    std::fill(p.begin(), p.end(), .5f);
    std::fill(mom.begin(), mom.end(), 0.f);
    std::fill(g.begin(), g.end(), 0.f);
    float decay_expected = .5f;
    for (int it = 0; it < 3; ++it) {
      step(p, mom, g, rows, cols, .95f, .02f, .1f, x, a, a2, b, bx);
      decay_expected *= 1.f - .02f * .1f;
    }
    for (size_t i = 0; i < count; ++i)
      ok &= p[i] == decay_expected && mom[i] == 0.f && x[i] == 0.f;
  }
  std::printf("Independent CUDA CPU-reference max parameter error: %.9g\n", max_error);
  std::printf("Independent CUDA CPU-reference max momentum error: %.9g\n", max_momentum_error);
  std::printf("bf16 tie and zero-update analytical tests: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

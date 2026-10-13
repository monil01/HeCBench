#pragma once
#include <algorithm>
#include <cstdlib>
#include <vector>

static const float dt = 1.e-1f;
static const float threshold = 1.e-2f;

struct Layer {
  int M, N, O;
  std::vector<float> output, preact, bias, weight;
  std::vector<float> d_output, d_preact, d_weight;
  Layer(int m, int n, int o) : M(m),N(n),O(o),output(o),preact(o),
      bias(n),weight(size_t(m)*n),d_output(o),d_preact(o),d_weight(size_t(m)*n) {
    // Preserve constructor draw order and construction before srand(123).
    for (int i = 0; i < N; ++i) {
      bias[i] = .5f-float(std::rand())/float(RAND_MAX);
      for (int j = 0; j < M; ++j)
        weight[size_t(i)*M+j] = .5f-float(std::rand())/float(RAND_MAX);
    }
  }
  void setOutput(const float* data) { std::copy(data,data+O,output.begin()); }
  void clear() {
    std::fill(output.begin(),output.end(),0.f);
    std::fill(preact.begin(),preact.end(),0.f);
  }
  void bp_clear() {
    std::fill(d_output.begin(),d_output.end(),0.f);
    std::fill(d_preact.begin(),d_preact.end(),0.f);
    std::fill(d_weight.begin(),d_weight.end(),0.f);
  }
};

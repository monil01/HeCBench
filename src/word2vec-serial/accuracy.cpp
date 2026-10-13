// Independent mathematical oracle: double precision direct dot products and
// explicit context-index lists, versus the float 128-lane production kernel.
// The production training algorithm is invoked once, never as its own oracle.
#include "cbow.cpp"
#include <cstdio>
#include <algorithm>
real *syn0;
int *table, *sen;
int vocab_size = 11, layer1_size = 131, layer1_size_aligned = 160;
int negative = 3, window = 4, table_size = 37;

int main() {
  size_t n = (size_t)vocab_size * layer1_size_aligned;
  syn0 = (real *)std::calloc(n, sizeof(real));
  table = (int *)std::malloc(table_size * sizeof(int));
  for (int i = 0; i < table_size; ++i) table[i] = (i * 7) % vocab_size;
  for (size_t i = 0; i < n; ++i) syn0[i] = ((int)(i % 31) - 15) * 0.003f;
  initializeCPU();
  for (size_t i = 0; i < n; ++i) syn1neg[i] = ((int)(i % 19) - 9) * 0.002f;
  std::vector<double> input(syn0, syn0 + n), output(syn1neg.begin(), syn1neg.end());
  unsigned int seeds[MAX_SENTENCE_LENGTH];
  std::srand(123);
  for (int p = 0; p < MAX_SENTENCE_LENGTH; ++p) seeds[p] = (unsigned int)std::rand();
  for (int s = 0; s < 2; ++s) {
    sentence_alpha[s] = s ? 0.017f : 0.025f;
    for (int p = 0; p < MAX_SENTENCE_LENGTH; ++p)
      sen[s * MAX_SENTENCE_LENGTH + p] = (p * 3 + s * 5) % vocab_size;
  }
  for (int p = 0; p < MAX_SENTENCE_LENGTH; ++p) {
    unsigned int state = seeds[p];
    for (int s = 0; s < 2; ++s) {
      state = state * 1664525u + 1013904223u;
      int radius = window - state % window;
      std::vector<int> contexts;
      for (int q = std::max(0, p - radius); q <= std::min(MAX_SENTENCE_LENGTH - 1, p + radius); ++q)
        if (q != p) contexts.push_back(sen[s * MAX_SENTENCE_LENGTH + q]);
      std::vector<double> mean(layer1_size, 0), delta(layer1_size, 0);
      for (int context : contexts)
        for (int c = 0; c < layer1_size; ++c) mean[c] += input[context * layer1_size_aligned + c] / contexts.size();
      int word = sen[s * MAX_SENTENCE_LENGTH + p];
      for (int sample = 0; sample <= negative; ++sample) {
        int target = word;
        if (sample) {
          state = state * 1664525u + 1013904223u;
          target = table[state % table_size];
          if (!target) target = state % (vocab_size - 1) + 1;
          if (target == word) continue;
        }
        int row = target * layer1_size_aligned;
        double dot = 0;
        for (int c = 0; c < layer1_size; ++c) dot += mean[c] * output[row + c];
        double probability;
        if (dot > 6) probability = 1;
        else if (dot < -6) probability = 0;
        else {
          int index = (int)((dot + 6) * 83); // Source uses integer 1000/6/2.
          double e = std::exp((index / 1000.0 * 2 - 1) * 6);
          probability = e / (e + 1);
        }
        double gradient = ((sample == 0 ? 1 : 0) - probability) * sentence_alpha[s];
        for (int c = 0; c < layer1_size; ++c) {
          delta[c] += gradient * output[row + c];
          output[row + c] += gradient * mean[c];
        }
      }
      for (int context : contexts)
        for (int c = 0; c < layer1_size; ++c) input[context * layer1_size_aligned + c] += delta[c];
    }
    seeds[p] = state;
  }
  TrainCPU(2);
  double maximum = 0;
  size_t checked = 0;
  for (int row = 0; row < vocab_size; ++row) for (int c = 0; c < layer1_size; ++c) {
    size_t i = (size_t)row * layer1_size_aligned + c;
    double errors[2] = {std::abs(syn0[i] - input[i]), std::abs(syn1neg[i] - output[i])};
    double expected[2] = {input[i], output[i]};
    for (int k = 0; k < 2; ++k) {
      maximum = std::max(maximum, errors[k]);
      if (!std::isfinite(errors[k]) || errors[k] > 1e-3 * std::max(1.0, std::abs(expected[k]))) {
        std::printf("FAIL row=%d dim=%d matrix=%d error=%.9g\n", row, c, k, errors[k]); return 1;
      }
      ++checked;
    }
  }
  for (int p = 0; p < MAX_SENTENCE_LENGTH; ++p)
    if (seeds[p] != random_state[p]) { std::puts("FAIL RNG state"); return 1; }
  std::printf("PASS independent double oracle: %zu weights, 1024 RNG states, max_abs_error=%.9g\n", checked, maximum);
  cleanUpCPU(); std::free(syn0); std::free(table);
}

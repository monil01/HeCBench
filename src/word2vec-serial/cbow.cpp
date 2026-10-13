#include "cbow.h"
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstring>

extern real *syn0;
extern int *table, *sen;
extern int vocab_size, layer1_size, layer1_size_aligned, negative, window, table_size;
real sentence_alpha[MAX_SENTENCE_NUM];
static real expTable[EXP_TABLE_SIZE];
static std::vector<real> syn1neg;
static unsigned int random_state[MAX_SENTENCE_LENGTH];

void initializeCPU() {
  for (int i = 0; i < EXP_TABLE_SIZE; ++i) {
    expTable[i] = std::exp((i / (real)EXP_TABLE_SIZE * 2 - 1) * MAX_EXP);
    expTable[i] /= expTable[i] + 1;
  }
  if (negative > 0) syn1neg.assign((size_t)vocab_size * layer1_size_aligned, 0);
  sen = (int *)std::calloc(MAX_SENTENCE_NUM * MAX_SENTENCE_LENGTH, sizeof(int));
  std::srand(123);
  for (int i = 0; i < MAX_SENTENCE_LENGTH; ++i) random_state[i] = (unsigned int)std::rand();
}

// Serialize the CUDA logical positions in increasing order. Each position
// traverses the six-sentence batch before advancing to the next position.
// CUDA's shared weight writes race; this is the deterministic serial order.
void TrainCPU(int sentence_num) {
  std::vector<real> hidden(layer1_size), error(layer1_size);
  for (int position = 0; position < MAX_SENTENCE_LENGTH; ++position) {
    unsigned int rng = random_state[position];
    for (int sentence = 0; sentence < sentence_num; ++sentence) {
      std::fill(hidden.begin(), hidden.end(), 0);
      std::fill(error.begin(), error.end(), 0);
      rng = rng * 1664525u + 1013904223u;
      int b = rng % window;
      int word = sen[sentence * MAX_SENTENCE_LENGTH + position];
      int count = 0;
      for (int a = b; a < window * 2 + 1 - b; ++a) {
        if (a == window) continue;
        int w = position - window + a;
        if (w < 0 || w >= MAX_SENTENCE_LENGTH) continue;
        int context = sen[sentence * MAX_SENTENCE_LENGTH + w];
        for (int c = 0; c < layer1_size; ++c)
          hidden[c] += syn0[(size_t)context * layer1_size_aligned + c];
        ++count;
      }
      if (!count) continue;
      for (int c = 0; c < layer1_size; ++c) hidden[c] /= count;
      if (negative > 0) for (int d = 0; d <= negative; ++d) {
        int target = word, label = 1;
        if (d) {
          rng = rng * 1664525u + 1013904223u;
          target = table[rng % table_size];
          if (target == 0) target = rng % (vocab_size - 1) + 1;
          if (target == word) continue;
          label = 0;
        }
        size_t offset = (size_t)target * layer1_size_aligned;
        // Match the 128-lane source reduction with explicit scalar loops.
        real partial[128] = {};
        for (int lane = 0; lane < 128; ++lane)
          for (int c = lane; c < layer1_size; c += 128)
            partial[lane] += hidden[c] * syn1neg[offset + c];
        for (int stride = 64; stride > 0; stride /= 2)
          for (int lane = 0; lane < stride; ++lane)
            partial[lane] += partial[lane + stride];
        real f = partial[0], g;
        if (f > MAX_EXP) g = (label - 1) * sentence_alpha[sentence];
        else if (f < -MAX_EXP) g = label * sentence_alpha[sentence];
        else g = (label - expTable[(int)((f + MAX_EXP) * (EXP_TABLE_SIZE / MAX_EXP / 2))]) * sentence_alpha[sentence];
        for (int c = 0; c < layer1_size; ++c) {
          error[c] += g * syn1neg[offset + c];
          syn1neg[offset + c] += g * hidden[c];
        }
      }
      for (int a = b; a < window * 2 + 1 - b; ++a) {
        if (a == window) continue;
        int w = position - window + a;
        if (w < 0 || w >= MAX_SENTENCE_LENGTH) continue;
        int context = sen[sentence * MAX_SENTENCE_LENGTH + w];
        for (int c = 0; c < layer1_size; ++c)
          syn0[(size_t)context * layer1_size_aligned + c] += error[c];
      }
    }
    random_state[position] = rng;
  }
}

void cleanUpCPU() {
  syn1neg.clear();
  std::free(sen);
}

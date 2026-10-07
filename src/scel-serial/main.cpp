#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

#include "reference.h"

static void SigmoidCrossEntropyWithLogitsKernel(
    int outer_size, int inner_size, bool log_D_trick, bool unjoined_lr_loss,
    const float *logits_ptr, const float *targets_ptr, float *out_ptr) {
  for (int i = 0; i < outer_size; i++) {
    float value = 0.0f;
    for (int in_idx = i * inner_size; in_idx < (i + 1) * inner_size; in_idx++) {
      float lgt = logits_ptr[in_idx];
      float tgt = targets_ptr[in_idx];
      if (unjoined_lr_loss) {
        value += unjoined_sigmoid_xent_forward(lgt, tgt);
      } else {
        value += log_D_trick ?
                 sigmoid_xent_forward_with_log_d_trick(lgt, tgt) :
                 sigmoid_xent_forward(lgt, tgt);
      }
    }
    out_ptr[i] = -value / inner_size;
  }
}

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::printf("Usage: %s <outer size> <inner_size> <repeat>\n", argv[0]);
    return 1;
  }

  const int outer_size = std::atoi(argv[1]);
  const int inner_size = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);

  int input_size = (outer_size + 1) * inner_size;
  int output_size = outer_size;

  std::default_random_engine generator(123);
  std::normal_distribution<float> distribution(0.0f, 1.0f);

  float *logits = (float *)std::malloc((size_t)input_size * sizeof(float));
  float *targets = (float *)std::malloc((size_t)input_size * sizeof(float));
  float *out = (float *)std::malloc((size_t)output_size * sizeof(float));
  float *ref = (float *)std::malloc((size_t)output_size * sizeof(float));
  if (logits == NULL || targets == NULL || out == NULL || ref == NULL) {
    return 1;
  }

  for (int i = 0; i < input_size; i++) {
    logits[i] = distribution(generator);
    targets[i] = distribution(generator) + 1.0f;
  }

  bool ok = true;
  for (int unjoined_lr_loss = 0; unjoined_lr_loss <= 1; unjoined_lr_loss++) {
    int logD = (unjoined_lr_loss == 0) ? 1 : 0;
    for (int logD_trick = 0; logD_trick <= logD; logD_trick++) {
      auto start = std::chrono::steady_clock::now();
      for (int r = 0; r < repeat; r++) {
        SigmoidCrossEntropyWithLogitsKernel(outer_size, inner_size, logD_trick,
                                            unjoined_lr_loss, logits, targets,
                                            out);
      }
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      std::printf("Average execution time of SigmoidCrossEntropyWithLogits kernel: %f (us)\n",
                  (time * 1e-3f) / repeat);

      reference(outer_size, inner_size, logD_trick, unjoined_lr_loss, logits,
                targets, ref);
      for (int i = 0; i < output_size; i++) {
        if (std::fabs(ref[i] - out[i]) > 1e-3f) {
          ok = false;
          break;
        }
      }
    }
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");

  std::free(logits);
  std::free(targets);
  std::free(out);
  std::free(ref);
  return ok ? 0 : 1;
}

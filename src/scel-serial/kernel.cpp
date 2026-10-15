#include "kernel.h"
#include "functions.h"
void SigmoidCrossEntropyWithLogitsKernel(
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

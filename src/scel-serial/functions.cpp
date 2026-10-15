// Original SCEL helpers; license retained in LICENSE.
#include <math.h>
#if defined(__CUDACC__) || defined(__HIPCC__)
  #define HOST_DEVICE __host__ __device__
#else
  #define HOST_DEVICE
#endif

HOST_DEVICE
float sigmoid_xent_forward(float lgt, float tgt) {
  return lgt * (tgt - (lgt >= 0.f)) - logf(1.f + expf(lgt - 2.f * lgt * (lgt >= 0.f)));
}

HOST_DEVICE
float sigmoid_partition(float lgt) {
  return lgt * (lgt >= 0.f) + logf(1.f + expf(lgt - 2.f * lgt * (lgt >= 0.f)));
}

HOST_DEVICE
float sigmoid_xent_forward_with_log_d_trick(float lgt, float tgt) {
  return (2.f * tgt - 1.f) * (lgt - sigmoid_partition(lgt));
}

HOST_DEVICE
float unjoined_sigmoid_xent_forward(float lgt, float tgt) {
  return lgt * tgt + (tgt - 1.f) * lgt * (lgt >= 0.f) -
      (1.f - tgt) * logf(1.f + expf(lgt - 2.f * lgt * (lgt >= 0.f)));
}
